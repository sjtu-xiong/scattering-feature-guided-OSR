import torch
import torch.nn as nn
import os
from torch import optim
from tqdm import tqdm
from loadda import Dataload as Dataload2
from Bconv_new import AconvNet, BconvNet
from sklearn.manifold import TSNE 
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
my_font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
# import matplotlib.font_manager
# fonts = matplotlib.font_manager.findSystemFonts()
# print(fonts)
# plt.rcParams['font.sans-serif'] = ['SimHei']
from prettytable import PrettyTable
from torch.optim import lr_scheduler
from loss.ARPLoss import *
from utils import Logger, save_networks, load_networks
from utils import AverageMeter
import evaluation
import lossmse as LOSS

class ConfusionMatrix(object):
    """
    注意，如果显示的图像不全，是matplotlib版本问题
    本例程使用matplotlib-3.2.1(windows and ubuntu)绘制正常
    需要额外安装prettytable库
    """
    def __init__(self, num_classes: int, labels: list):
        self.matrix = np.zeros((num_classes, num_classes))
        self.num_classes = num_classes
        self.labels = labels

    def update(self, preds, labels):
        for p, t in zip(preds, labels):
            self.matrix[p, t] += 1

    def summary(self):
        # calculate accuracy
        sum_TP = 0
        for i in range(self.num_classes):
            sum_TP += self.matrix[i, i]
        print(self.matrix)
        acc = sum_TP / np.sum(self.matrix)
        print("the model accuracy is ", acc)

        # precision, recall, specificity
        table = PrettyTable()
        table.field_names = ["", "Precision", "Recall", "Specificity"]
        for i in range(self.num_classes):
            TP = self.matrix[i, i]
            FP = np.sum(self.matrix[i, :]) - TP
            FN = np.sum(self.matrix[:, i]) - TP
            TN = np.sum(self.matrix) - TP - FP - FN
            Precision = round(TP / (TP + FP), 3) if TP + FP != 0 else 0.
            Recall = round(TP / (TP + FN), 3) if TP + FN != 0 else 0.
            Specificity = round(TN / (TN + FP), 3) if TN + FP != 0 else 0.
            table.add_row([self.labels[i], Precision, Recall, Specificity])
        print(table)

    def plot(self,pic_nmae):
        matrix = self.matrix
        matrix = matrix / matrix.sum(axis=0)
        matrix = np.array([[round(j,2) for j in matrix[i]] for i in range(len(matrix))])
        print(matrix)
        plt.figure()
        plt.imshow(matrix, cmap=plt.cm.Blues)

        # 设置x轴坐标label

        plt.xticks(range(self.num_classes), self.labels, rotation=0,fontproperties=my_font)
        # 设置y轴坐标label
        plt.yticks(range(self.num_classes), self.labels,fontproperties=my_font)
        # 显示colorbar
        plt.colorbar()
        plt.xlabel('真实类别',fontproperties=my_font,fontsize=12)
        plt.ylabel('预测类别',fontproperties=my_font,fontsize=12)
        plt.title('混淆矩阵',fontproperties=my_font,fontsize=14)

        # 在图中标注数量/概率信息
        thresh = matrix.max() / 2
        for x in range(self.num_classes):
            for y in range(self.num_classes):
                # 注意这里的matrix[y, x]不是matrix[x, y]
                info = matrix[y, x]
                plt.text(x, y, info,
                         verticalalignment='center',
                         horizontalalignment='center',
                         color="white" if info > thresh else "black")
        plt.tight_layout()
        # plt.show()
        plt.savefig(pic_nmae+'Confusion.png',dpi=200)

class Counter:
    def __init__(self):
        self.count, self.sum, self.avg = 0, 0, 0
        return

    def update(self, value, num_updata=1):
        self.count += num_updata
        self.sum += value * num_updata
        self.avg = self.sum / self.count
        return

    def clear(self):
        self.count, self.sum, self.avg = 0, 0, 0
        return

def cal_acc_angel(loader, model, device):
    acc = 0.0
    num = 0
    with torch.no_grad():
        bar = tqdm(loader)
        for alldata in bar:
            data, labels, A_dis, angel = read2(alldata)
            num += len(angel)
            (_,angel_output), restruct_output = model(data.to(device))
            predict_y = torch.max(angel_output, dim=1)[1]
            acc += torch.eq(predict_y, angel.to(device)).sum().item()
    return (acc/num)

def cal_acc_class(loader, model, device):
    acc = 0.0
    num = 0
    with torch.no_grad():
        bar = tqdm(loader)
        for alldata in bar:
            data, labels, A_dis, angel = read2(alldata)
            num += len(labels)
            class_output, restruct_output,_ = model(data.to(device))
            predict_y = torch.max(class_output, dim=1)[1]
            acc += torch.eq(predict_y, labels.to(device)).sum().item()
    return (acc/num)

def read(alldata):
    data, labels, A_dis, angel = alldata
    data, A_dis = data.view(data.size(0), 1, -1), A_dis.view(A_dis.size(0), 1, -1)
    labels, angel = labels.squeeze(), angel.squeeze()
    return data, labels, A_dis, angel

def read2(alldata):
    data, labels = alldata
    data = data.view(data.size(0), 1, -1)
    labels = labels.squeeze()
    return data, labels, data, labels

from matplotlib import cm

def plot_with_labels(lowDWeights, labels, epoch, savedir):

    plt.cla() #clear当前活动的坐标轴
    X, Y = lowDWeights[:, 0], lowDWeights[:, 1] #把Tensor的第1列和第2列,也就是TSNE之后的前两个特征提取出来,作为X,Y
    for x, y, s in zip(X, Y, labels):
        c = cm.rainbow(int(255 * s / 7));
        plt.text(x, y, s, backgroundcolor=c, fontsize=9)
        # plt.text(x, y, str(s),color=c,fontdict={'weight': 'bold', 'size': 9}) #在指定位置放置文本
    plt.xlim(X.min(), X.max());
    plt.ylim(Y.min(), Y.max());
    plt.title('t-SNE Visual')
    plt.savefig(savedir+'visual{}.png'.format(epoch), dpi=600)

    # plt.show()
    # plt.pause(0.01)

def train(net, criterion, optimizer, trainloader, valloader, epoch=None, **options):
    net.train()
    losses = AverageMeter()
    # torch.cuda.empty_cache()
    loss_all = 0
    for batch_idx, alldata in enumerate(trainloader):
        data, labels,_,_ = read2(alldata)
        if options['use_gpu']:
            data, labels = data.cuda(), labels.cuda()

        with torch.set_grad_enabled(True):
            optimizer.zero_grad()
            x, y = net(data)
            if epoch < 1:
                logits, loss = criterion(x, y, labels)
            else:
                logits, loss = criterion(x, y, labels, features=options['features_center'][-1])

            if torch.isnan(loss):
                print("Nan at epoch:", epoch, "step:",batch_idx)
                loss = 0.0
                continue

            loss.backward()
            optimizer.step()

        losses.update(loss.item(), labels.size(0))
        loss_all = losses.avg

        # if (batch_idx+1) % options['print_freq'] == 0:
        #     print("Batch {}/{}\t Loss {:.6f} ({:.6f})" \
        #           .format(batch_idx+1, len(trainloader), losses.val, losses.avg))
    # calculate the features center
    net.eval()
    centers = [[] for _ in range(options['num_classes'])]
    for batch_idx, alldata in enumerate(trainloader):
        data, labels,_,_ = read2(alldata)
        if options['use_gpu']:
            data, labels = data.cuda(), labels.cuda()

        with torch.set_grad_enabled(False):
            x, y = net(data)
            for i in range(options['num_classes']):
                labeli = [x for x, val in enumerate(labels) if val==i]
                centers[i].append(x[labeli, :])
    centeravg = []
    for i in range(options['num_classes']):
        centeri = torch.cat(centers[i], dim=0)
        centeri = torch.mean(centeri, dim=0)
        centeravg.append(centeri)
    options['features_center'].pop()
    options['features_center'].append(torch.stack(centeravg, dim=0))
    # print(options['features_center'])
    # torch.save(options['features_center'], 'test/{}epoch.pt'.format(epoch+1))

    total = 0
    correct = 0
    with torch.no_grad():
        for alldata in valloader:
            data, labels,_,_ = read2(alldata)
            if options['use_gpu']:
                data, labels = data.cuda(), labels.cuda()

            with torch.set_grad_enabled(False):
                x, y = net(data)
                logits, _ = criterion(x, y)
                predictions = logits.data.max(1)[1]
                total += labels.size(0)
                correct += (predictions == labels.data).sum()
        acc = correct / total
    return loss_all, acc

def test(net, criterion, testloader, outloader, epoch=None, **options):
    net.eval()
    correct, total = 0, 0

    torch.cuda.empty_cache()

    _pred_k, _pred_u, _labels = [], [], []
    x_k, y_k, x_u, y_u = [], [], [], []

    with torch.no_grad():
        for alldata in testloader:
            data, labels,_,_ = read2(alldata)
            if options['use_gpu']:
                data, labels = data.cuda(), labels.cuda()

            with torch.set_grad_enabled(False):
                x, y = net(data)
                x_k.append(x.data.cpu().numpy())
                y_k.append(y.data.cpu().numpy())
                logits, _ = criterion(x, y)
                predictions = logits.data.max(1)[1]
                total += labels.size(0)
                correct += (predictions == labels.data).sum()

                _pred_k.append(logits.data.cpu().numpy())
                _labels.append(labels.data.cpu().numpy())

        for batch_idx, alldata in enumerate(outloader):
            data, labels,_,_ = read2(alldata)
            if options['use_gpu']:
                data, labels = data.cuda(), labels.cuda()

            with torch.set_grad_enabled(False):
                x, y = net(data)
                x_u.append(x.data.cpu().numpy())
                y_u.append(y.data.cpu().numpy())
                # x, y = net(data, return_feature=True)
                logits, _ = criterion(x, y)
                _pred_u.append(logits.data.cpu().numpy())

    # Accuracy
    acc = float(correct) * 100. / float(total)
    # print('Acc: {:.5f}'.format(acc))

    _pred_k = np.concatenate(_pred_k, 0)
    _pred_u = np.concatenate(_pred_u, 0)
    _labels = np.concatenate(_labels, 0)

    x_k = np.concatenate(x_k, 0)
    y_k = np.concatenate(y_k, 0)
    x_u = np.concatenate(x_u, 0)
    y_u = np.concatenate(y_u, 0)
    if (epoch+1) % 1 == 0:
        np.savez(options['save_np']+str(epoch+1)+'saved_data.npz',
             _pred_k =_pred_k,
             _pred_u =_pred_u,
             _labels =_labels,
             x_k=x_k,
             y_k=y_k,
             x_u=x_u,
             y_u=y_u)

    # Out-of-Distribution detction evaluation
    x1, x2 = np.max(_pred_k, axis=1), np.max(_pred_u, axis=1)
    results = evaluation.metric_ood(x1, x2)['Bas']

    # OSCR
    _oscr_socre = evaluation.compute_oscr(_pred_k, _pred_u, _labels)

    results['ACC'] = acc
    results['OSCR'] = _oscr_socre * 100.

    return results

def jieshi_main(args):
    device = args.device
    print("using gpu:{} device.".format(args.gpu))
    # SNR = '20/'
    dir = args.datadir
    all_list = ['lunshi.mat', 'tanke.mat', 'kache.mat']
    all_list = [dir+x for x in all_list]
    dataset = Dataload2(all_list)   # 本次实验所使用的数据，静止、运动、静止+运动

    save_dir = args.output
    os.makedirs(save_dir, exist_ok=True)
    if not os.path.exists(save_dir):
        os.mkdir(save_dir)

    batch_size = args.batch_size
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
    print('Using {} Dataloader workers every process'.format(nw))
    train_dataset = dataset.load_train(save_dir)
    train_num = len(train_dataset)
    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=batch_size, shuffle=True,
                                               num_workers=nw, drop_last=False)

    validate_dataset = dataset.load_val(save_dir)
    val_num = len(validate_dataset)
    val_loader = torch.utils.data.DataLoader(validate_dataset,
                                                  batch_size=batch_size, shuffle=False,
                                                  num_workers=nw, drop_last=False)
    test_dataset = dataset.load_test(save_dir)
    test_num = len(test_dataset)
    test_loader = torch.utils.data.DataLoader(test_dataset,
                                                  batch_size=batch_size, shuffle=False,
                                                  num_workers=nw)

    print("using {} signals for training, {} signals for validation,{} signals for test."
          .format(train_num, val_num, test_num))

    classes = args.classes
    net = AconvNet(num_classes=classes)
    net.to(device)


    # class_indict = {0:"轮式车",1:"坦克4",2:"卡车",3:"坦克8"}
    class_indict = {i: str(i) for i in range(classes)}
    Labels = [label for _, label in class_indict.items()]


    # angel_sup = LOSS.sup_loss
    angel_criterion = nn.CrossEntropyLoss()
    # angel_criterion1 = nn.MSELoss()
    # angel_criterion1 = LOSS.cos_loss
    # restruct_criterion = nn.MSELoss()
    restruct_criterion = LOSS.NewMSELoss()
    optimizer = optim.Adam(net.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[20, 50, 100, 150, 200, 250, 300], gamma=0.7)
    epochs = args.epochs
    best_acc = 0.0
    train_steps = len(train_loader)
    valid_steps = len(val_loader)
    print('steps', train_steps, valid_steps)
    train_loss = []
    train_angel = []
    train_restruct = []
    val_loss = []
    val_angel = []
    val_restruct = []
    train_acc = []
    val_acc = []

    for epoch in range(epochs):
        confusion = ConfusionMatrix(num_classes=classes, labels=Labels)
        # train
        net.train()
        scheduler.step()
        running_loss = 0.0
        angel_lossing = 0.0
        restruct_lossing = 0.0

        train_bar = tqdm(train_loader)
        for step, alldata in enumerate(train_bar):
            data, labels, A_dis, angel = read2(alldata)
            (angel_fea, angel_output), restruct_output = net(data.to(device))

            # angel_res = (angel / 100.0 - 1.0).view(angel.size(0),1)
            # angel = (angel / 20 % 9).long()

            loss_angel_class0 = angel_criterion(angel_output, angel.to(device))

            loss_angel_class = loss_angel_class0

            # loss_sup = angel_sup(angel_fea, angel.to(device))
            loss_angel = loss_angel_class #+ loss_sup
            # if epoch > 300:
            #     loss_angel = loss_angel_class

            loss_restruct = restruct_criterion(restruct_output, A_dis.to(device))
            if torch.isnan(loss_restruct) or torch.isnan(loss_angel):
                print("Nan at epoch:", epoch, "step:", step)
                loss_angel = 0.0
                loss_restruct = 0.0
                continue
            loss = loss_angel + loss_restruct
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # print statistics
            angel_lossing += loss_angel.item()
            restruct_lossing += loss_restruct.item()
            running_loss += loss.item()
            # train_loss.append(loss.item())
            train_bar.desc = "train epoch[{}/{}] loss:{:.3f} loss_angel:{:.3f} loss_restruct:{:.3f}".format(epoch + 1, epochs, loss, loss_angel, loss_restruct)


        train_angel.append(angel_lossing/train_steps)
        train_restruct.append(restruct_lossing/train_steps)
        train_loss.append(running_loss/train_steps)
        print("angel_loss:{:.3f} restruct_loss:{:.3f} train_loss:{:.3f}".format(train_angel[-1], train_restruct[-1], train_loss[-1]))
        # validate
        net.eval()
        valid_loss = Counter()
        valid_angel = Counter()
        valid_restruct = Counter()
        with torch.no_grad():
            val_bar = tqdm(val_loader)
            for val_data in val_bar:
                data, labels, A_dis, angel = read2(val_data)
                (angel_fea,angel_output), restruct_output = net(data.to(device))
                # angel_res = (angel / 100.0 - 1.0).view(angel.size(0),1)
                # angel = (angel / 20 % 9).long()
                loss_angel = angel_criterion(angel_output, angel.to(device))
                # loss_sup = angel_sup(angel_fea, angel.to(device))
                # loss_sup2 = angel_sup(angel_fea, labels.to(device))
                loss_angel = loss_angel #+ loss_sup
                loss_restruct = restruct_criterion(restruct_output, A_dis.to(device))
                loss = loss_angel + loss_restruct
                valid_angel.update(float(loss_angel.item()))
                valid_restruct.update(float(loss_restruct.item()))
                valid_loss.update(float(loss.item()))
            val_angel.append(valid_angel.avg)
            val_restruct.append(valid_restruct.avg)
            val_loss.append(valid_loss.avg)

        print("angel_loss:{:.3f} restruct_loss:{:.3f} val_loss:{:.3f}".format(val_angel[-1], val_restruct[-1], val_loss[-1]))

        train_accurate = cal_acc_angel(train_loader, net, device)
        val_accurate = cal_acc_angel(val_loader, net, device)
        test_accurate = cal_acc_angel(test_loader, net, device)


        train_acc.append(train_accurate)
        val_acc.append(val_accurate)
        print('[epoch %d] train_loss: %.3f  val_accuracy: %.3f train_accuracy: %.3f test_accuracy: %.3f' %
              (epoch + 1, running_loss/train_steps, val_accurate, train_accurate, test_accurate))

        if val_accurate > best_acc:
            best_acc = val_accurate
            # pred_labels,labels = test_con(test_loader, net, device)
            # confusion.update(np.array(pred_labels), np.array(labels))
            # confusion.plot(pic_nmae=save_dir+str(epoch)+'-'+str(test_accurate))
            # confusion.summary()
            save_path = save_dir + '{}epoch-{:.3f}train-{:.3f}val-{:.3f}test.pth'.format(epoch+1, train_accurate, val_accurate, test_accurate)
            torch.save(net.state_dict(), save_path)

        if (epoch+1) % 10 ==0:
            best_acc = val_accurate
            save_path = save_dir + '{}epoch-{:.3f}train-{:.3f}val-{:.3f}test.pth'.format(epoch+1, train_accurate, val_accurate, test_accurate)
            torch.save(net.state_dict(), save_path)
            with open(save_dir+'conclusion300.csv', 'w') as outf:
                writer = csv.writer(outf, dialect='excel')
                writer.writerow(tuple(train_angel))
                writer.writerow(tuple(train_restruct))
                writer.writerow(tuple(train_loss))
                writer.writerow(tuple(val_angel))
                writer.writerow(tuple(val_restruct))
                writer.writerow(tuple(val_loss))
                writer.writerow(tuple(train_acc))
                writer.writerow(tuple(val_acc))

    print('Finished Training')

    with open(save_dir+'conclusion300.csv', 'w') as outf:
        writer = csv.writer(outf, dialect='excel')
        writer.writerow(tuple(train_angel))
        writer.writerow(tuple(train_restruct))
        writer.writerow(tuple(train_loss))
        writer.writerow(tuple(val_angel))
        writer.writerow(tuple(val_restruct))
        writer.writerow(tuple(val_loss))
        writer.writerow(tuple(train_acc))
        writer.writerow(tuple(val_acc))
from torch.utils.data import Dataset
class MyDataset(Dataset):
    def __init__(self, data, labels, A_dis, angel, idx):
        self.data = data
        self.labels = labels
        self.A_dis = A_dis
        self.angel = angel
        self.idx = idx

    def __getitem__(self, index):
        data, labels, A_dis, angel, idx = self.data[index], self.labels[index], self.A_dis[index], self.angel[index], self.idx[index]
        # if labels > 0:
        #     labels -= 1
        return data, labels

    def __len__(self):
        return len(self.labels)

def main_worker(args):
    def load_dataset(dir):
        data, labels = torch.load(dir)
        A_dis, angel = data,labels
        index = torch.arange(len(labels))
        dataset = MyDataset(data, labels, A_dis, angel, index)
        return dataset

    device = args.device
    print("using gpu:{} device.".format(args.gpu))

    save_dir = args.output
    # save_dir_class = save_dir + 'basic-noA-CBD4/'
    # save_dir_class = save_dir + 'kuobasic-noA-CBD1/'
    save_dir_class = save_dir + 'basic-fus0.5xz-3/'
    # save_dir_class = save_dir + '3kuobasic-noA/'
    # save_dir_class = save_dir + '4kuobasic-fus0.5xz/'
    os.makedirs(save_dir_class, exist_ok = True)

    batch_size = args.batch_size
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
    print('Using {} Dataloader workers every process'.format(nw))

    train_dataset = load_dataset(save_dir+'train_tensor.pt')
    train_num = len(train_dataset)
    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=batch_size, shuffle=True,
                                               num_workers=nw,drop_last=False)

    validate_dataset = load_dataset(save_dir+'val_tensor.pt')
    val_num = len(validate_dataset)
    val_loader = torch.utils.data.DataLoader(validate_dataset,
                                                  batch_size=batch_size, shuffle=False,
                                                  num_workers=nw, drop_last=False)
    test_dataset = load_dataset(save_dir+'test_tensor.pt')
    test_num = len(test_dataset)
    test_loader = torch.utils.data.DataLoader(test_dataset,
                                                  batch_size=batch_size, shuffle=False,
                                                  num_workers=nw)

    print("using {} signals for training, {} signals for validation,{} signals for test."
          .format(train_num, val_num, test_num))

    out_dir = args.datadir
    out_list = ['alunshi.mat', 'atank.mat']
    # out_list = ['alunshi.mat', 'atank.mat','radar.mat','missle.mat','transport.mat']

    out_list = [out_dir+x for x in out_list]
    datasetout = Dataload2(out_list, ratio=0.0, val=1.0)

    out_dataset = datasetout.load_val()
    out_num = len(out_dataset)
    out_loader = torch.utils.data.DataLoader(out_dataset,
                                                  batch_size=batch_size, shuffle=False,
                                                  num_workers=nw)

    print("using {} signals for out_detection".format(out_num))
    classes = args.classes

    # net = CBD(num_classes=args.classes)
    # net = BconvNet(num_classes=args.classes, model_weights=None)
    net = BconvNet(num_classes=args.classes, model_weights=args.output + args.weights)
    net.to(device)


    options = {
    'use_gpu': True,
    'eval': False,
    'optim': 'Adam',
    'loss': 'ARPL',
    'weight_pl': 0.1,
    'temp': 1,
    'num_classes': args.classes,
    'feat_dim': args.classes*66,
    'features_center': [torch.randn(args.classes, args.classes*66)],
    'lr': args.lr,
    'stepsize': 0,
    'max_epoch': 100,
    'eval_freq': 1,
    'save_np':save_dir_class,
    }

    criterion = ARPLoss(**options)
    criterion.to(device)

    if options['eval']:
        net, criterion = load_networks(net, save_dir, name='', criterion=criterion)
        results = test(net, criterion, test_loader, out_loader, epoch=0, **options)
        print("Acc (%): {:.3f}\t AUROC (%): {:.3f}\t OSCR (%): {:.3f}\t".format(results['ACC'], results['AUROC'], results['OSCR']))

        return results

    params_list = [{'params': net.parameters()},
                {'params': criterion.parameters()}]

    if options['optim'] == 'Adam':
        optimizer = torch.optim.Adam(params_list, lr=options['lr'])
    else:
        optimizer = torch.optim.SGD(params_list, lr=options['lr'], momentum=0.9, weight_decay=1e-4)
    if options['stepsize'] > 0:
        scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=[30,60,90,120], gamma=0.9)

    train_loss = []
    train_acc = []
    val_acc = []
    val_oscr = []
    test_acc = []
    test_oscr = []


    for epoch in range(options['max_epoch']):
        loss, acc = train(net, criterion, optimizer, train_loader, val_loader, epoch=epoch, **options)
        train_loss.append(loss)
        train_acc.append(acc)
        results_val = test(net, criterion, val_loader, out_loader, epoch=epoch, **options)
        val_acc.append(results_val['ACC'])
        val_oscr.append(results_val['OSCR'])

        print("==> Epoch {}/{}: Loss:{:.4f} Acc:{:.4f}".format(epoch+1, options['max_epoch'], loss, acc))
        if options['eval_freq'] > 0 and (epoch+1) % options['eval_freq'] == 0 or (epoch+1) == options['max_epoch']:
            print("==> Test", options['loss'])
            results = test(net, criterion, test_loader, out_loader, epoch=epoch, **options)
            test_acc.append(results['ACC'])
            test_oscr.append(results['OSCR'])
            print("Acc (%): {:.3f}\t AUROC (%): {:.3f}\t OSCR (%): {:.3f}\t".format(results['ACC'], results['AUROC'], results['OSCR']))
            save_networks(net, save_dir_class, name='epoch'+str(epoch+1)+'-'+'acc{:.2f}-auroc{:.2f}-OSCR{:.2f}'.format(results['ACC'], results['AUROC'], results['OSCR']), criterion=criterion)
            with open(save_dir+'conclusion100.csv', 'w') as outf:
                writer = csv.writer(outf, dialect='excel')
                writer.writerow(tuple(train_loss))
                writer.writerow(tuple(train_acc))
                writer.writerow(tuple(val_acc))
                writer.writerow(tuple(val_oscr))
                writer.writerow(tuple(test_acc))
                writer.writerow(tuple(test_oscr))

        if options['stepsize'] > 0: scheduler.step()

import argparse
if __name__ == '__main__':


    parser = argparse.ArgumentParser(description='Jieshi')
    parser.add_argument('-gpu', '--gpu', type=str, nargs='?', default='1', help="device id to run")
    parser.add_argument('-epoch', '--epochs', type=int, default=100, help="maximum epoch")
    parser.add_argument('-bs', '--batch_size', type=int, default=32, help="batch_size")
    parser.add_argument('-lr', '--lr', type=float, default=0.008, help="learning rate")
    parser.add_argument('-c', '--classes', type=int, default=3, help="num classes")
    parser.add_argument('-out', '--output', type=str, default='model_new/3che+2wei_-5/')
    parser.add_argument('-dir', '--datadir', type=str, default='data/run_noise/-5/')
    parser.add_argument('-weights', '--weights', type=str, default='a52epoch-0.726train-0.912val-0.922test.pth')

    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    args.device = torch.device('cuda')
    # random_seed = 3407
    # torch.manual_seed(random_seed)

    # print('可解释预训练')
    # jieshi_main(args)
    print('分类训练')
    main_worker(args)





