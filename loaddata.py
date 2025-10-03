
import numpy as np
import h5py
import torch
from torch.utils.data import Dataset, ConcatDataset, DataLoader
import scipy.io as sio
import torch.nn as nn
import random
class Recycle(nn.Module):
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, signal):
        if random.uniform(0, 1) < self.p:  # 按概率执行该操作
            k_re = int((2*np.random.random()-1)*signal.size(1))
            signal = torch.roll(signal, k_re, 1)
            return signal
        else:
            return signal
class Mask(nn.Module):
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, signal, mask_ratio=0.1):
        if random.uniform(0, 1) < self.p:  # 按概率执行该操作
            mask_len = int(signal.size(1)*mask_ratio)
            mask_start = int(np.random.random()*signal.size(1)) - mask_len
            signal[:, mask_start:mask_start+mask_len] = torch.tensor(0.0)
            return signal
        else:
            return signal
class Mirror(nn.Module):
    def __init__(self, p=0.5):
        self.p = p
    def __call__(self, signal):
        if random.uniform(0, 1) < self.p:  # 按概率执行该操作
            signal = signal.flip(dims=[1])
            return signal
        else:
            return signal
class RandomNoise(nn.Module):
    def __init__(self, snr=10, p=0.5):
        self.p = p
        self.snr = snr
    def __call__(self, signal):
        if random.uniform(0, 1) < self.p:  # 按概率执行该操作
            batch_size, len_s = signal.shape
            Ps = torch.sum(torch.pow(signal, 2)) / len_s
            Pn = Ps / (np.power(10, self.snr / 10))
            noise = torch.randn(len_s) * np.sqrt(Pn)
            return signal + noise
        else:
            return signal

trans = nn.Sequential(Recycle(), Mask())

class MyDataset(Dataset):
    def __init__(self, sig, labels, idx, aug = False):
        self.sig = sig
        self.labels = labels
        self.idx = idx # 我的例子中label是一样的，如果你的不同，再增加一个即可
        self.aug = aug

    def __getitem__(self, index):
        sig, labels, idx = self.sig[index], self.labels[index], self.idx[index]
        # if labels > 0:
        #     labels -= 1
        if self.aug:
            sig = trans(sig)
        return sig, labels

    def __len__(self):
        return len(self.labels)

class Dataload(object):
    def __init__(self, filename_list, ratio=0.7, val=0.15):
        self.ratio, self.val = ratio, val
        self.data = []
        self.label = []
        for i in range(len(filename_list)):
            # data = h5py.File(filename_list[i], 'r')
            data = sio.loadmat(filename_list[i])
            self.data.append(data['all_data'])
            self.label.append(data['all_label'])
        self.data = np.concatenate(self.data, axis=0)
        self.label = np.concatenate(self.label, axis=0)
        self.data = torch.from_numpy(self.data).type(torch.FloatTensor)
        self.label = torch.from_numpy(self.label).type(torch.LongTensor)
        self.data = self.data.view(self.data.size(0), 1, -1)
        self.label = self.label.view(self.label.size(0))
        self.num = len(self.label)
        self.select_index = torch.randperm(self.num)
        self.data, self.label = self.data[self.select_index, :], self.label[self.select_index]

    def load_train(self, savepath=None, augs=True):
        sig = self.data[0:int(self.num*self.ratio), :]
        label = self.label[0:int(self.num*self.ratio)]
        if savepath:
            torch.save([sig,label], savepath+'train_tensor.pt')
        train_index = torch.arange(int(self.num*self.ratio))
        train_dataset = MyDataset(sig, label, train_index, aug=augs)
        return train_dataset

    def load_val(self, savepath=None):
        sig = self.data[int(self.num*self.ratio):int(self.num*(self.ratio+self.val)), :]
        label = self.label[int(self.num*self.ratio):int(self.num*(self.ratio+self.val))]
        if savepath:
            torch.save([sig,label], savepath+'val_tensor.pt')
        val_index = torch.arange(int(self.num*(self.ratio+self.val))-int(self.num*self.ratio))
        val_dataset = MyDataset(sig, label, val_index)
        return val_dataset

    def load_test(self, savepath=None):
        sig = self.data[int(self.num*(self.ratio+self.val)):, :]
        label = self.label[int(self.num*(self.ratio+self.val)):]
        if savepath:
            torch.save([sig,label], savepath+'test_tensor.pt')
        test_index = torch.arange(self.num - int(self.num*(self.ratio+self.val)))
        test_dataset = MyDataset(sig, label, test_index)
        return test_dataset

# if __name__ == '__main__':
#     A = Dataload(['car.mat'])
#     test_dataset = A.load_test()
#     test_load = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=4, drop_last=False)
#     for k in range(4):
#         for data, labels in test_load:
#             da = data
#             la = labels
#
#         for i, data in enumerate(test_load):
#             sigs, label = data
#             print(label)
#             print('end')
