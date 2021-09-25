import matplotlib.pyplot as plt
import numpy as np
import torch
import gc
from joblib import Parallel
import sys
from time import time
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

    def start(self, key):
        self.start_times[key] = time()

    def stop(self, key):
        if key not in self.elapsed_times.keys():
            self.elapsed_times[key] = 0

        if key in self.start_times.keys():
            self.elapsed_times[key] += time() - self.start_times[key]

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
    
    def __init__(self, data, buffer_nbatches, batch_size, shuffle=True):
        
        self.buffer_nbatches = buffer_nbatches
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.data = data
        
        self.num_batches = len(data)//batch_size + int(len(data)%batch_size!=0)
        
        assert buffer_nbatches <= len(self.data)//self.batch_size, "too many batches in buffer" 
        assert isinstance(data, T), "'data' must be a torch.Tensor"        
        
        self.buffer = torch.zeros( size =(batch_size *buffer_nbatches, *data.shape[1:]), dtype=data.dtype, device=torch.device("cuda:0"))
        self.transient = torch.zeros( size =(batch_size, *data.shape[1:]), dtype=data.dtype, device=torch.device("cuda:0"))
        
        op = (np.random.permutation if self.shuffle else np.arange)

        self.batches_idxs  = split(op(len(self.data)), self.batch_size)

        # data idxs going to the buffer
        self.buffered_idxs = np.r_[self.batches_idxs[:self.buffer_nbatches]].flatten()

        # data idxs that will be fetched into trainsient every time
        if self.num_batches>self.buffer_nbatches:
            self.fetched_idxs  = self.batches_idxs[self.buffer_nbatches:] 
            self.fetched_idxs = [j for i in self.fetched_idxs for j in i] # flatten
        else:
            self.fetched_idxs = None
                
        # fill in the fixed buffer
        self.buffer[:] = self.data[self.buffered_idxs]

        # idxs on buffer
        self.buffer_order = op(len(self.buffer))

    def __iter__(self):

        if self.shuffle:
            if self.fetched_idxs is not None:
                self.fetched_idxs = np.random.permutation(self.fetched_idxs)
            self.buffer_order = np.random.permutation(len(self.buffer))

        self.n = 0
        return self
    

    def __next__(self):
        if self.n < self.num_batches:
            self.n += 1            
            if self.n<=self.buffer_nbatches:
                idxs = self.buffer_order[(self.n-1)*self.batch_size:self.n*self.batch_size]
                # use data from the fixed buffer
                return self.buffer[idxs]
            else:
                idxs = self.fetched_idxs[(self.n-1-self.buffer_nbatches)*self.batch_size:(self.n-self.buffer_nbatches)*self.batch_size]
                # load data into transient buffer
                self.transient[:len(idxs)] = self.data[idxs]
                return self.transient[:len(idxs)]
            
        else:
            raise StopIteration
            
    def __len__(self):
        return self.num_batches 

    def free(self):
        del self.buffer
        del self.transient
        gc.collect()
        torch.cuda.empty_cache()

    def copy_idxs_to(self, other):
        other.buffer_order = self.buffer_order
        other.fetched_idxs = self.fetched_idxs
        other.batches_idxs = self.batches_idxs
        other.buffered_idxs = self.buffered_idxs

class GPUBufferSet:
    
    def __init__(self, datas, buffer_nbatches, batch_size, shuffle=True):
        assert np.std([len(data) for data in datas])==0, "all datas must have the same len"
        
        self.buffers = [GPUBuffer(data, buffer_nbatches, batch_size, shuffle) for data in datas]
        for b in self.buffers[1:]:
            self.buffers[0].copy_idxs_to(b)
        
    def __iter__(self):
        
        self.buffers[0].__iter__()
        
        for b in self.buffers[1:]:
            b.__iter__()
            self.buffers[0].copy_idxs_to(b)
            
        return self
    
    def __next__(self):
        return [b.__next__() for b in self.buffers]
    
    def __len__(self):
        return len(self.buffers[0])

    def free(self):
        for b in self.buffers:
            b.free()