import numpy as np
import torch
import wfe.datamodules.transforms as wfetransforms
from torchvision.transforms import Compose
from wfe.datamodules.sentinel_datamodule import SentinelDataModule
import matplotlib.pyplot as plt
from wfe.datamodules.datasets import sentinel_datasets
from importlib import reload
from wfe.models.modules import xblocktc
from pytorch_lightning import Trainer
from sklearn.cluster import KMeans
import pandas as pd

from progressbar import progressbar as pbar
import os, pickle
from wfe.data.utils import mParallel
from joblib import Parallel, delayed

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.manifold import TSNE

pdistance = lambda x,y: np.mean(np.abs(x-y))
psim      = lambda x,y: 1-pdistance(x,y)
psdistance = lambda x,y: np.mean((x-y)**2)
pssim      = lambda x,y: 1-psdistance(x,y)


def subplots(n_imgs, n_cols, usizex=3, usizey=3 ):
    n_rows = n_imgs//n_cols + int(n_imgs%n_cols!=0)
    fig = plt.figure(figsize=(n_cols*usizex, n_rows*usizey))
    
    for i in range(n_imgs):
        ax = fig.add_subplot(n_rows, n_cols, i+1)
        yield ax


class XBlock_analysis:
    
    def __init__(self, model_path, cache_path="/wfe/data/colombia", chip_ids_dataframe=None):
        """
        chip_ids_dataframe: must have two columns 'patch_id', 'chip_id' 
                            if present only this chipds will be considered
        """
        self.model_path = model_path
        self.cache_path = cache_path
        self.path_encodings = cache_path+"/encodings/"+model_path.split("/")[-1]
        os.makedirs(self.path_encodings, exist_ok=True)
        with open(model_path+"_args.pkl", "rb") as f:
            self.args1, self.args2 = pickle.load(f)

        self.chip_ids_dataframe = chip_ids_dataframe
            

    def init_chips(self, batch_size=32, num_workers=40, seed=72):
        transform = Compose(
            [
                wfetransforms.ItemDropKey(['path', 'label']),
                wfetransforms.ItemNormalize(
                    mean=sentinel_datasets.MEAN,
                    std=sentinel_datasets.STD,
                    keys=['chip'],
                    normalize_class = wfetransforms.Normalize_numpy
                ),
            ],
        )       
            
        sdm = SentinelDataModule(
                transforms= transform,
                batch_size= batch_size,
                num_workers = num_workers,
                cache_path = self.cache_path,
                generate_cache = False,
                seed = seed
        )
        sdm.prepare_data()
        sdm.setup()

        for batch in pbar(sdm.train_dataloader(), max_value=len(sdm.train_dataset)//sdm.batch_size):
            bchip = batch['chip'].cpu().detach().numpy()
            btimestamps = np.r_[batch['timestamps']].T
            bpatch_ids = batch['metadata']['patch_id']
            bchip_ids = batch['metadata']['chip_id']
            for i in range(len(bchip)):

                if self.chip_ids_dataframe is None or \
                   ((bpatch_ids[i] in self.chip_ids_dataframe.patch_id.values) and \
                    (bchip_ids[i] in self.chip_ids_dataframe.chip_id.values)):

                    patch_id = batch['metadata']['patch_id'][i]
                    chip_id  = batch['metadata']['chip_id'][i]

                    fpath = f"{self.path_encodings}/{patch_id}__{chip_id}.pkl"
                
                    if os.path.isfile(fpath):
                        continue
                
                    r = {
                         'chip': bchip[i],
                         'timestamps': btimestamps[i],
                         'patch_id': patch_id,
                         'chip_id': chip_id,
                         'corners': {
                                     'nw': batch['metadata']['corners']['nw'][i],
                                     'se': batch['metadata']['corners']['se'][i]
                                    }
                        }                

                    with open(fpath, "wb") as f:
                        pickle.dump(r, f)          
        
    def xinit_chips(self, batch_size=32, num_workers=40, seed=72, n_jobs=60):
        """
        using train_dataset and joblib for parallelization
        """
        transform = Compose(
            [
                wfetransforms.ItemDropKey(['path', 'label']),
                wfetransforms.ItemNormalize(
                    mean=sentinel_datasets.MEAN,
                    std=sentinel_datasets.STD,
                    keys=['chip'],
                    normalize_class = wfetransforms.Normalize_numpy
                ),
            ],
        )       
            
        sdm = SentinelDataModule(
                transforms= transform,
                batch_size= batch_size,
                num_workers = num_workers,
                cache_path = self.cache_path,
                generate_cache = False,
                seed = seed
        )
        sdm.prepare_data()
        sdm.setup()
        
        
        def init_chipset(idxs):
            for i in idxs:

                item = sdm.train_dataset[i]
                patch_id = item['metadata']['patch_id']
                chip_id  = item['metadata']['chip_id']    

                if self.chip_ids_dataframe is None or \
                   ((patch_id in self.chip_ids_dataframe.patch_id.values) and \
                    (chip_id in self.chip_ids_dataframe.chip_id.values)):

                    fpath = f"{self.path_encodings}/{patch_id}__{chip_id}.pkl"

                    if os.path.isfile(fpath):
                        continue

                    r = {
                         'chip': item['chip'],
                         'timestamps': item['timestamps'],
                         'patch_id': patch_id,
                         'chip_id': chip_id,
                         'corners': {
                                     'nw': item['metadata']['corners']['nw'],
                                     'se': item['metadata']['corners']['se']
                                    }
                        }                

                    with open(fpath, "wb") as f:
                        pickle.dump(r, f)  

        ranges = np.array_split(range(len(sdm.train_dataset)), 1000)
        print (f"computing in {len(ranges)} steps", flush=True)
        
        mParallel(n_jobs=60, verbose=30)(delayed(init_chipset)(idxs) for idxs in ranges);



    def add_embeddings(self, n_jobs=10):
        print ("loading model ...")
        model = eval(f"xblocktc.{self.args2['xblockmodel_class']}(n_channels=11, **self.args1, **self.args2)")
        model.load_state_dict(torch.load(self.model_path+".ckpt"))
        
        fnames = os.listdir(self.path_encodings)
        if len(fnames)==0:
            raise ValueError("no precomputed chips. run 'init_chips' first") 

        print ("there are", len(fnames), "chips")

        def process_file(fname):
            fpath = f'{self.path_encodings}/{fname}'
            if not os.path.isfile(fpath):
                return 
            with open(fpath, 'rb') as f:
                    item = pickle.load(f)

            if not 'encoding' in item.keys():
                item['encoding'] = model.forward_embedding(torch.Tensor(item['chip'])).cpu().detach().numpy()
                with open(fpath, 'wb') as f:
                    item = pickle.dump(item,f)

        mParallel(n_jobs=n_jobs, verbose=30)(delayed(process_file)(fname) for fname in fnames);
        
        
        
    def load_embeddings(self, n_jobs=10):
        def has_clouds(chip):
            """
            heuristic to check if a chip has clouds
            """
            chip = chip[[0,1,2]].transpose(1,2,0)
            pctls_check = np.alltrue([np.percentile(chip[:,:,i].flatten(), 95)>.5 for i in range(3)])
            imgs_mean = chip.mean(axis=(0,1))
            mean_check = np.alltrue(imgs_mean>.3) or np.alltrue(imgs_mean>.1)

            return mean_check or pctls_check
        
        

        def load_and_filter(path_encodings, fname):

            with open(f'{path_encodings}/{fname}', 'rb') as f:
                item = pickle.load(f)

            no_clouds = np.r_[[not has_clouds(i) for i in item['chip']]]
            items = []
            idxs_noclouds = np.argwhere(no_clouds)[:,0]
            idxs_noclouds = idxs_noclouds[np.argsort(np.r_[item['timestamps']][idxs_noclouds])]
            for idx in idxs_noclouds:
                img = item['chip'][idx][[0,1,2]].transpose(1,2,0)
                img = (img-np.min(img))/(np.max(img)-np.min(img))

                r = {
                    'img': img,
                    'timestamp': item['timestamps'][idx],
                    'encoding': item['encoding'][idx],
                    'corners': item['corners'],
                    'chip_id': item['patch_id'] + "__" + item['chip_id']
                }

                items.append(r)

            return items
        
        fnames = os.listdir(self.path_encodings)   
        if len(fnames)==0:
            raise ValueError("no precomputed embeddgins. run 'add_embeddings' first") 
        bitems = mParallel(n_jobs=n_jobs, verbose=30)(delayed(load_and_filter)(self.path_encodings, fname) for fname in fnames);
        # assemble all items from the different jobs
        import itertools
        self.items = {
            k: [i[k] for i in itertools.chain(*bitems)] for k in bitems[0][0].keys()
        }
        
        self.qe = np.r_[self.items['encoding']]
        self.qmonths = [i[5:7] for i in self.items['timestamp']]
        self.qmonthsy = [i[:7] for i in self.items['timestamp']]
        
    def cluster(self, n_clusters=4):
        from sklearn.cluster import MiniBatchKMeans

        self.km = MiniBatchKMeans (n_clusters=4)
        self.km.fit(self.qe)
        self.qc = self.km.predict(self.qe)
        
    def plot_clusters_per_month(self):
        month_cluster = pd.DataFrame( [self.qmonthsy, self.qc], index=['month', 'cluster']).T.groupby(['cluster','month']).size().unstack().fillna(0)
        
        (month_cluster/month_cluster.sum(axis=0)).T.plot(kind='bar', figsize=(20,2))
        plt.title("distribution of clusters per month (same month adds up to 1)")
        plt.grid();
        (month_cluster.T/month_cluster.T.sum(axis=0)).plot(kind='bar', figsize=(20,2))
        plt.title("distribution of months per cluster (same color adds up to 1)")
        plt.grid();
        
        
    def tsne(self):
        path_encodings_tsne = self.path_encodings + ".tsne"

        if os.path.isfile(path_encodings_tsne):
            with open(path_encodings_tsne, "rb") as f:
                tqe = pickle.load(f)

        else:
            #tsne = TSNE(n_components=2, learning_rate=150, perplexity=130, angle=0.1, verbose=1)
            tsne = TSNE(n_components=3,  verbose=3, n_jobs=30)
            tqe = tsne.fit_transform(self.qe)
            with open(path_encodings_tsne, "wb") as f:
                pickle.dump(tqe, f)
        self.tqe = tqe
        
        pqe = pd.DataFrame(tqe, columns=["tsne0", "tsne1", "tsne2"])
        pqe['cluster'] = self.qc
        pqe['month'] = self.qmonths
        pqe['monthy'] = self.qmonthsy
        pqe['chip_id'] = self.items['chip_id']
        pqe['timestamp'] = self.items['timestamp']
        self.pqe = pqe
        
    def plot_tsne(self, tsne_dims=[0,1]):
        assert len(tsne_dims)==2 and np.alltrue(np.r_[tsne_dims]>=0) and np.alltrue(np.r_[tsne_dims])<=2
        t0, t1 = f"tsne{tsne_dims[0]}", f"tsne{tsne_dims[1]}"
        ccolors = ["steelblue", "orange", "green", "red"]

        plt.figure(figsize=(10,6))
        for i in np.unique(self.pqe.cluster):
            ctsne = self.pqe[self.pqe.cluster==i][[t0, t1]].values
            plt.scatter( ctsne[:,0], ctsne[:,1], alpha=.01, color=ccolors[i])
            plt.scatter( ctsne[0,0], ctsne[0,1], label=f"cluster {i}", alpha=1, color=ccolors[i])
        plt.grid();
        plt.legend();
        
        
    def plot_tsne_per_monthy(self, tsne_dims=[0,1]):
        assert len(tsne_dims)==2 and np.alltrue(np.r_[tsne_dims]>=0) and np.alltrue(np.r_[tsne_dims])<=2
        t0, t1 = f"tsne{tsne_dims[0]}", f"tsne{tsne_dims[1]}"
        plt.figure(figsize=(40,5))
        for i, x in enumerate(np.sort(np.unique(self.pqe.monthy))):
            plt.subplot(2,12,i+1)
            ctsne = self.pqe[self.pqe.monthy==x][[t0, t1]].values

            plt.hist2d( ctsne[:,0], ctsne[:,1], bins=100, density=False, cmax=10, cmap = plt.cm.Reds)
            plt.title(f"month {x} ({len(ctsne)})")
            plt.colorbar()

        plt.tight_layout()

    def plot_tsne_per_month(self, tsne_dims=[0,1]):
        assert len(tsne_dims)==2 and np.alltrue(np.r_[tsne_dims]>=0) and np.alltrue(np.r_[tsne_dims])<=2
        t0, t1 = f"tsne{tsne_dims[0]}", f"tsne{tsne_dims[1]}"
        plt.figure(figsize=(40,3))
        for i, x in enumerate(np.sort(np.unique(self.pqe.month))):
            plt.subplot(1,12,i+1)
            ctsne = self.pqe[self.pqe.month==x][[t0, t1]].values

            plt.hist2d( ctsne[:,0], ctsne[:,1], bins=100, density=False, cmax=10, cmap = plt.cm.Reds)
            plt.title(f"month {x} ({len(ctsne)})")
            plt.colorbar()

        plt.tight_layout()
        
    def plot_tsne_most_common_months(self, tsne_dims=[0,1]):
        assert len(tsne_dims)==2 and np.alltrue(np.r_[tsne_dims]>=0) and np.alltrue(np.r_[tsne_dims])<=2
        t0, t1 = f"tsne{tsne_dims[0]}", f"tsne{tsne_dims[1]}"
        binsx = np.linspace(self.pqe[t0].values.min(), self.pqe[t0].values.max(), 101)
        binsy = np.linspace(self.pqe[t1].values.min(), self.pqe[t1].values.max(), 101)

        mh = []
        for x in np.sort(np.unique(self.pqe.month.values)):
            ctsne = self.pqe[self.pqe.month==x][[t0, t1]].values
            h, ex, ey = np.histogram2d(ctsne[:,0], ctsne[:,1], bins=[binsx, binsy])
            h = h / np.sum(h)
            mh.append(h)
        mh = np.r_[mh]

        plt.figure(figsize=(8,8))
        k = np.argmax(mh, axis=0).astype(np.float32)
        k[mh.sum(axis=0)<1e-10] = np.nan
        plt.imshow(k.T, origin="lower", cmap=plt.cm.turbo)
        plt.colorbar()
        plt.title("most common month in tsne space\nmonths 0 to 11")
        
    def plot_tsne_trajectories(self, chip_id=None, metric=psim, tsne_dims=[0,1]):
        assert len(tsne_dims)==2 and np.alltrue(np.r_[tsne_dims]>=0) and np.alltrue(np.r_[tsne_dims])<=2
        t0, t1 = f"tsne{tsne_dims[0]}", f"tsne{tsne_dims[1]}"
        
        from scipy.interpolate import splprep, splev
        def smooth_parametric_curve(x,y, smooth_factor=20, k=3, n_points=500):
            tck, u = splprep([x, y], s=smooth_factor, k=k)
            new_points = splev(np.linspace(np.min(u),np.max(u),n_points), tck)
            return new_points

        if chip_id is None:
            chip_ids = np.unique(self.pqe.chip_id)
            chip_id = np.random.choice(chip_ids)
        
        chip_ts = self.pqe[self.pqe.chip_id==chip_id].sort_values(by="monthy")
        n = len(chip_ts)

        plt.figure(figsize=(25,5))
        for i in range(n):
            month = chip_ts.iloc[i].month
            plt.subplot(2,12,int(month)+12*int(chip_ts.iloc[i].timestamp[:4]=='2020'))
            item_idx = chip_ts.index[i]
            plt.imshow(self.items['img'][item_idx])
            assert chip_ts.iloc[i].timestamp == self.items['timestamp'][item_idx]
            plt.title(self.items['timestamp'][item_idx].split("_")[0])
            plt.axis("off")
        plt.figure(figsize=(10,5))
        plt.subplot(121)
        x,y = chip_ts[t0].values, chip_ts[t1].values

        nx, ny = smooth_parametric_curve(x,y, smooth_factor= .2, k=2)
        plt.scatter(x,y, label="chip_id", color="black")
        plt.plot(nx, ny, label="chip_id", color="red")
        for i in range(len(x)):
            plt.text(x[i]+.1, y[i], chip_ts['monthy'].values[i])
        plt.xlabel(t0)
        plt.ylabel(t1)
        plt.title(chip_id)
        plt.scatter( self.pqe[t0], self.pqe[t1], alpha=.002, color="gray")

        plt.subplot(122)
        encs = np.r_[[self.items['encoding'][i] for i in chip_ts.index]]
        sims = pd.DataFrame([[i,j,metric(encs[i],encs[j])] for j in range(i) for i in range(len(encs))], columns=["i", "j", "metric"])
        qntiles = np.linspace(0,100,21)
        pntiles = np.percentile(sims['metric'].values, qntiles)
        plt.plot(qntiles, pntiles)
        for i in [20, 80]:
            plt.axvline(i, color="black", ls="--")
        plt.grid();
        plt.xlabel("percentile")
        plt.ylabel("metric")
        plt.tight_layout()
        return chip_id
        
    def plot_chip_clusters(self, n_clusters=3, chip_id=None):
        if chip_id is None:
            chip_ids = np.unique(self.pqe.chip_id)
            chip_id = np.random.choice(chip_ids)

        chip_ts = self.pqe[self.pqe.chip_id==chip_id].sort_values(by="monthy")

        imgs    = np.r_[[self.items['img'][i] for i in chip_ts.index]]
        encs    = np.r_[[self.items['encoding'][i] for i in chip_ts.index]]
        tstamps = np.r_[[self.items['timestamp'][i] for i in chip_ts.index]]
        x,y = chip_ts['tsne0'].values, chip_ts['tsne1'].values

        km = KMeans(n_clusters=n_clusters)
        km.fit(encs)
        c = km.predict(encs)

        for cluster_nb in range(km.n_clusters):
            cimgs = imgs[c==cluster_nb]
            ctstamps = tstamps[c==cluster_nb]
            for img,tstamp, ax in zip (cimgs, ctstamps, subplots(len(cimgs), n_cols=12, usizex=2, usizey=2)):
                ax.imshow(img)
                plt.title(tstamp[:7])
                plt.axis("off")
            plt.tight_layout()

    def compute_month_sequences(self):
        def next_month_fn(monthy):
            y,m = [int(i) for i in monthy.split("-")]
            if m==12:
                y+=1
                m=1
            else:
                m+=1
            return f"{y:4d}-{m:02d}"

        my = np.min(self.pqe.monthy)
        next_month = {}
        for _ in range(24):
            next_month[my] = next_month_fn(my)
            my = next_month[my]

        self.pqe = self.pqe.sort_values(by=['chip_id', 'monthy'])


        next_tsne0, next_tsne1 = [], []

        for i in pbar(range(len(self.pqe)-1)): 
            this = self.pqe.iloc[i]
            nm = self.pqe.iloc[i+1]
            if nm.monthy == next_month[this.monthy]:
                next_tsne0.append(nm.tsne0)
                next_tsne1.append(nm.tsne1)
            else:
                next_tsne0.append(None)
                next_tsne1.append(None)

        self.pqe['next_tsne0'] = next_tsne0+[None]
        self.pqe['next_tsne1'] = next_tsne1+[None]
        self.pqe['dtsne0'] = self.pqe['next_tsne0'] - self.pqe['tsne0']
        self.pqe['dtsne1'] = self.pqe['next_tsne1'] - self.pqe['tsne1']

        self.pqe['dtsne_len'] = np.sqrt(self.pqe['dtsne0']**2 + self.pqe['dtsne1']**2)
        self.pqe['dntsne0'] = self.pqe['dtsne0'] / self.pqe['dtsne_len']
        self.pqe['dntsne1'] = self.pqe['dtsne1'] / self.pqe['dtsne_len']
        self.pqe['dtsne_angle'] = np.angle(self.pqe.dntsne0 + self.pqe.dntsne1*1j)*360/(2*np.pi)

    def plot_monthy_direction_vector_magnitudes(self):
        dpqe = self.pqe.dropna()
        for m,ax in zip(np.sort(np.unique(dpqe.monthy)),  subplots(24, n_cols=12, usizex=2, usizey=2)):
            k = dpqe[dpqe.monthy==m].dtsne_len.values
            ax.hist(k, bins=80, density=True);
            plt.title(f"{m}")
        plt.tight_layout()

    def plot_monthy_direction_vector_angle(self):
        dpqe = self.pqe.dropna()
        for m,ax in zip(np.sort(np.unique(dpqe.monthy)),  subplots(24, n_cols=12, usizex=2, usizey=2)):
            k = dpqe[dpqe.monthy==m].dtsne_angle.values
            ax.hist(k, bins=80, density=True);
            #plt.title(f"{m}\n{np.mean(k):.1f} +-{np.std(k):.3f}")
            plt.title(f"{m}")
        plt.tight_layout()

    def plot_month_direction_vectors(self, month_str="11"):
        m = month_str
        dpqe = self.pqe.dropna()
        fig = plt.figure(figsize=(10,10))
        ax = fig.add_subplot(111)
        k = dpqe[dpqe.month==m].sample(1000)
        for i in range(len(k)):
            kk = k.iloc[i]
            ax.arrow(kk.tsne0, kk.tsne1, kk.dntsne0*1., kk.dntsne1*1., head_width=.6, head_length=.6, fc='red', ec='red', alpha=.5)
        plt.title(f"month {m}")
        plt.grid()

    def plot_month_classification(self, on="tsne"):
        
        assert on in ['tsne', "embeddings"]

        if on=="tsne":
            X = self.tqe
        else:
            X = self.qe
            
        y = self.pqe.month.values.astype(int)

        Xtr, Xts, ytr, yts = train_test_split(X, y, test_size=0.3)    
        
        r = []
        for max_depth in pbar(range(5,150,5)):
            estimator = RandomForestClassifier(n_jobs=40, max_depth=max_depth, n_estimators=10, class_weight="balanced")
            estimator.fit(Xtr, ytr)
            ptr = estimator.predict(Xtr)
            pts = estimator.predict(Xts)
            r.append( {
                "max_depth": max_depth,
                "estimator": estimator,
                "preds_tr": ptr,
                "preds_ts": pts,
                "acc_tr": np.mean(ptr==ytr),
                "acc_ts": np.mean(pts==yts)

            })
        r = pd.DataFrame(r)

        best = r.iloc[r.acc_ts.argmax()]
        ptr, pts = best.preds_tr, best.preds_ts


        for vals, label, ax in zip([r.acc_tr, r.acc_ts], ["train", "test"], subplots(2, n_cols=2, usizex=5)):
            ax.plot(r.max_depth, vals, label=label)
            plt.grid();
            plt.legend();
            plt.xlabel("max_depth")
            plt.ylabel("accuracy")
        plt.tight_layout()

        from sklearn.metrics import confusion_matrix

        best = r.iloc[r.acc_ts.argmax()]
        ptr, pts = best.preds_tr, best.preds_ts
        print ("best maxdepth", best.max_depth)
        for yy,pp,tt,ax in zip([ytr, yts], [ptr, pts], ['train', 'test'], subplots(2,2, usizex=5)):
            cm = confusion_matrix(yy, pp)
            cm = cm/np.sum(cm)
            cm = (cm/np.sum(cm, axis=1).reshape(-1,1))
            plt.imshow(cm)
            plt.title(f"{tt} acc {cm.diagonal().mean():.3f}")
            plt.colorbar()
        plt.tight_layout()