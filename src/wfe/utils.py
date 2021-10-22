import matplotlib.pyplot as plt
import numpy as np
import torch
import gc
from joblib import Parallel
import sys
from time import time
from progressbar import progressbar as pbar
T = torch.Tensor

class mParallel(Parallel):
    """
    Substitutes joblib.Parallel with more verbose progress information.
    """

    def _print(self, msg, msg_args):
        if self.verbose > 10:
            fmsg = f'[{self}]: {msg % msg_args}'
            sys.stdout.write('\r ' + fmsg)
            sys.stdout.flush()


def subplots(elems, n_cols=None, usizex=3, usizey=3 ):
    
    if type(elems)==int:
        elems = np.arange(elems) 

    n_elems = len(elems)
    
    if n_cols is None:
        n_cols = n_elems if n_elems<=15 else 15
    
    n_rows = n_elems//n_cols + int(n_elems%n_cols!=0)
    fig = plt.figure(figsize=(n_cols*usizex, n_rows*usizey))
    
    for i in range(n_elems):
        ax = fig.add_subplot(n_rows, n_cols, i+1)
        yield ax, elems[i]

def get_bbox(fi, val):
    """
    fi: a 2D array
    val: a value in fi
    
    returns: the corners of the bounding box containing exactly all values of fi=val
    """
    if np.sum(fi==val)==0:
        return np.zeros([len(fi.shape)]*2)
    idxs = np.argwhere(fi==val)
    c1 = idxs.min(axis=0)
    c2 = idxs.max(axis=0)+1
    return np.r_[[c1, c2]]

def get_bbox_tensor(fi, val):
    if (fi==val).sum()==0:
        return torch.zeros([len(fi.shape)]*2)    
    idxs = torch.nonzero(fi==val)
    c1 = idxs.min(axis=0).values
    c2 = idxs.max(axis=0).values + 1
    return [c1, c2]


def cross_entropy(probs, target, eps=1e-5):
    """
    probs: array of size [n_predictions, n_classes]
    target: array of size [n_predictions] with the class predictions
    eps: small value added for numerica stability
    returns: mean log loss
    """
    return -np.mean([np.log(p[l] + eps) for p,l in zip(probs, target)])



## MEM utils ##
def mem_report():
    '''Report the memory usage of the tensor.storage in pytorch
    Both on CPUs and GPUs are reported'''

    def _mem_report(tensors, mem_type):
        '''Print the selected tensors of type
        There are two major storage types in our major concern:
            - GPU: tensors transferred to CUDA devices
            - CPU: tensors remaining on the system memory (usually unimportant)
        Args:
            - tensors: the tensors of specified type
            - mem_type: 'CPU' or 'GPU' in current implementation '''
        print('Storage on %s' %(mem_type))
        print('-'*LEN)
        total_numel = 0
        total_mem = 0
        visited_data = []
        for tensor in tensors:
            if tensor.is_sparse:
                continue
            # a data_ptr indicates a memory block allocated
            data_ptr = tensor.storage().data_ptr()
            if data_ptr in visited_data:
                continue
            visited_data.append(data_ptr)

            numel = tensor.storage().size()
            total_numel += numel
            element_size = tensor.storage().element_size()
            mem = numel*element_size /1024/1024 # 32bit=4Byte, MByte
            total_mem += mem
            element_type = type(tensor).__name__
            size = tuple(tensor.size())

            print('%s\t\t%s\t\t%.2f\t  %d %s' % (
                element_type,
                size,
                mem,
                data_ptr,
                tensor.is_pinned()) )
        print('-'*LEN)
        print('Total Tensors: %d \tUsed Memory Space: %.2f MBytes' % (total_numel, total_mem) )
        print('-'*LEN)

    LEN = 95
    print('='*LEN)
    objects = gc.get_objects()
    print('%s\t%s\t\t\t%s' %('Element type', 'Size', 'Used MEM(MBytes) data_ptr pinned') )
    tensors = [obj for obj in objects if torch.is_tensor(obj)]
    cuda_tensors = [t for t in tensors if t.is_cuda]
    host_tensors = [t for t in tensors if not t.is_cuda]
    _mem_report(cuda_tensors, 'GPU')
    _mem_report(host_tensors, 'CPU')
    print('='*LEN)

class ElapsedTimes:
    def __init__(self):
        self.start_times = {}
        self.elapsed_times = {}

    def __enter__(self):
        self.start_times[self.current_key] = time()
        return self        
        
    def __exit__(self, exc_type, exc_value, exc_traceback):
        key = self.current_key
        if key not in self.elapsed_times.keys():
            self.elapsed_times[key] = 0

        if key in self.start_times.keys():
            self.elapsed_times[key] += time() - self.start_times[key]
        
    def __call__(self, key):
        self.current_key = key
        return self

    def __repr__(self):
        return str(self.elapsed_times)

split = lambda a, chunk_size: [a[x:x+chunk_size] for x in np.arange(0, len(a), chunk_size)]

class GPUBuffer:
    
    """
    creates batches from data, and fixes the first 'buffer_nbatches' in GPU memory for the whole iteration.
    the rest of the batches are retrieved one by one from the data as they are requested.
    this causes the iterations to be very fast on the 'buffer_nbatches' since data is always in the GPU,
    and the rest of the iterations with the regular RAM -> GPU speed
    """
    
    def __init__(self, data, batch_size, buffer_nbatches=None, delay_fill_buffer=False, name="", shuffle=True):
        
        self.num_batches = len(data)//batch_size + int(len(data)%batch_size!=0)
        self.name = name
        if buffer_nbatches is None:
            buffer_nbatches = self.num_batches - int(len(data)%batch_size!=0)

        self.buffer_nbatches = buffer_nbatches
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.data = data
                
        assert buffer_nbatches - 1 <= len(self.data)//self.batch_size, "too many batches in buffer" 
        assert isinstance(data, T), "'data' must be a torch.Tensor"        
        
        self.buffer_size = batch_size * buffer_nbatches

        self.buffer = torch.zeros( size =(self.buffer_size, *data.shape[1:]), dtype=data.dtype, device=torch.device("cuda:0"))
        self.transient = torch.zeros( size =(batch_size, *data.shape[1:]), dtype=data.dtype, device=torch.device("cuda:0"))
        

        op = (np.random.permutation if self.shuffle else np.arange)

        self.batches_idxs_on_data  = split(op(len(self.data)), self.batch_size)

        # data idxs going to the buffer
        self.data_idxs_for_buffer = np.r_[[j for i in self.batches_idxs_on_data[:self.buffer_nbatches] for j in i]]

        # data idxs that will be fetched into trainsient every time
        if self.num_batches>self.buffer_nbatches:
            self.data_idxs_for_transient  = self.batches_idxs_on_data[self.buffer_nbatches:] 
            self.data_idxs_for_transient = np.r_[[j for i in self.data_idxs_for_transient for j in i]] # flatten
        else:
            self.data_idxs_for_transient = None
                
        # idxs on buffer now range from 0 to the len of the buffer
        self.buffer_idxs = op(self.buffer_size)

        # finally fill the buffer
        if not delay_fill_buffer :
            self.fill_buffer()

    def fill_buffer(self):
        # fill in the fixed buffer
        self.buffer[:] = self.data[self.data_idxs_for_buffer]


    def __iter__(self):

        if not "buffer" in dir(self):
            raise ValueError("the buffer has been freed from GPU memory, create a new one")

        if self.shuffle:
            if self.data_idxs_for_transient is not None:
                self.data_idxs_for_transient = np.random.permutation(self.data_idxs_for_transient)
            self.buffer_idxs = np.random.permutation(self.buffer_size)

        self.n = 0
        return self
    

    def __next__(self):
        if self.n < self.num_batches:
            self.n += 1            
            if self.n<=self.buffer_nbatches:
                idxs = self.buffer_idxs[(self.n-1)*self.batch_size:self.n*self.batch_size]
                # use data from the fixed buffer
                return self.buffer[idxs]
            else:
                idxs = self.data_idxs_for_transient[(self.n-1-self.buffer_nbatches)*self.batch_size:(self.n-self.buffer_nbatches)*self.batch_size]
                # load data into transient buffer
                self.transient[:len(idxs)] = self.data[idxs]
                return self.transient[:len(idxs)]
            
        else:
            raise StopIteration
            
    def __len__(self):
        return self.num_batches 

    def free(self):
        if "buffer" in dir(self):
            del self.buffer

        if "transient" in dir(self):
            del self.transient
        gc.collect()
        torch.cuda.empty_cache()

    def __del__(self):
        self.free()

    def copy_idxs_from(self, other):
        self.buffer_idxs = other.buffer_idxs
        self.data_idxs_for_transient = other.data_idxs_for_transient
        self.data_idxs_for_buffer = other.data_idxs_for_buffer
        self.batches_idxs_on_data = other.batches_idxs_on_data

class GPUBufferSet:

    """
    runs simultaneous GPUBuffers that must be of the same length
    """
    
    def __init__(self, datas, batch_size, buffer_nbatches=None, shuffle=True):

        assert np.std([len(data) for data in datas])==0, "all datas must have the same len"
        self.shuffle = shuffle
        # the first buffer sets the batches, shuffles, etc. and the rest follo

        self.buffers = [
                        GPUBuffer(datas[0], buffer_nbatches=buffer_nbatches, batch_size=batch_size, shuffle=shuffle) 
                       ]

        self.buffers += [
                          GPUBuffer(data, 
                                    buffer_nbatches=buffer_nbatches, 
                                    batch_size=batch_size, 
                                    shuffle=False, 
                                    delay_fill_buffer=True) \
                          for i,data in enumerate(datas[1:])
                        ]

        # ensure all buffers have the same indices on data
        for b in self.buffers[1:]:
            b.copy_idxs_from(self.buffers[0])
            b.fill_buffer()
        
    def __iter__(self):
        
        self.buffers[0].__iter__()
        
        for b in self.buffers[1:]:
            b.__iter__()
            b.copy_idxs_from(self.buffers[0])
            
        return self
    
    def __next__(self):
        return [b.__next__() for b in self.buffers]
    
    def __len__(self):
        return len(self.buffers[0])

    def free(self):
        if "buffers" in dir(self):
            for b in self.buffers:
                b.free()

    def __del__(self):
        self.free()


class GPUGroupedBufferSet():
    
    def __init__(self, buffer_set, group_batch_size, group_index, shuffle=True):
                
        self.buffer_set = buffer_set
        self.group_batch_size = group_batch_size
        self.group_index = group_index
        self.shuffle = shuffle
        
        # do an iteration on the group set to findout the number of groups
        print ("initializing groups", flush=True)
        self.num_groups = np.sum([len(np.unique(buffers[group_index].cpu().numpy())) for buffers in pbar(buffer_set)])
        print (f"there are {self.num_groups} groups")
        
        if buffer_set.shuffle:
            print ("warn, it is recommended that shuffle on the bufferset is turned off")
        
    def __call__(self):
        
        for b in self.buffer_set:
            groups = b[-1]
            group_ids = torch.unique(groups)
            if self.shuffle:
                group_ids = group_ids[torch.randperm(len(group_ids))]
            
            idx = 0
            while idx < len(group_ids):
                bgroup_ids = group_ids[idx:idx+self.group_batch_size]
                idx += len(bgroup_ids)
                
                bdata = []
                
                for group_id in bgroup_ids:
                    gidxs = groups == group_id
                    bdata.append( [d[gidxs] for d in b[:-1]] + [group_id])
                
                yield bdata
                

    def __iter__(self):
        self.iter = iter(self())
        return self

    def __next__(self):
        return next(self.iter)

    def __len__(self):
        return self.num_groups