import torch.nn as nn
import torch
import torch.nn.functional as F
from Bimodel import BimodelInte
class BasicConv1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super(BasicConv1D, self).__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm1d(out_channels)
        # self.relu = nn.ReLU(inplace=True)
        self.relu = nn.LeakyReLU(0.2)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        out = self.relu(x)
        return out

class ResBasicConv1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super(ResBasicConv1D, self).__init__()
        padding = (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        # self.relu = nn.ReLU(inplace=True)
        self.relu = nn.LeakyReLU(0.2)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride, padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        out = self.bn2(x)
        out += self.downsample(residual)
        out = self.relu(out)

        return out

class BranchConv1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super(BranchConv1D, self).__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        # self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self,x):
        x = self.conv(x)
        # x = self.bn(x)
        out = self.relu(x)
        return out

class Upsampling1D(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor):
        super(Upsampling1D, self).__init__()
        self.conv_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size=scale_factor, stride=scale_factor)

    def forward(self, x):
        x = self.conv_transpose(x)
        return x

# def weights_init(m):
#     classname = m.__class__.__name__
#     # TODO: what about fully-connected layers?
#     if classname.find('Conv') != -1:
#         m.weight.data.normal_(0.0, 0.05)
#     elif classname.find('BatchNorm') != -1:
#         m.weight.data.normal_(1.0, 0.02)
#         m.bias.data.fill_(0)

class AconvNet(nn.Module):
    def __init__(self, num_classes=3, dropout=0.25):
        super(AconvNet, self).__init__()
        self.conv1 = BasicConv1D(in_channels=1, out_channels=8, kernel_size=5)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv2 = BasicConv1D(in_channels=8, out_channels=16, kernel_size=5)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv3 = BasicConv1D(in_channels=16, out_channels=32, kernel_size=5)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv4 = BasicConv1D(in_channels=32, out_channels=64, kernel_size=5)
        self.pool4 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.blu2 = BranchConv1D(in_channels=16, out_channels=16, kernel_size=5)
        self.blu3 = BranchConv1D(in_channels=32, out_channels=32, kernel_size=5)
        self.blu4 = BranchConv1D(in_channels=64, out_channels=64, kernel_size=5)

        self.deconv2 = Upsampling1D(in_channels=16, out_channels=1, scale_factor=4)
        self.deconv3 = Upsampling1D(in_channels=32, out_channels=16, scale_factor=2)
        self.deconv4 = Upsampling1D(in_channels=64, out_channels=32, scale_factor=2)

        self.dropout = nn.Dropout(p=dropout)
        self.classify = nn.Conv1d(in_channels=64, out_channels=num_classes, kernel_size=3, stride=1, padding=1)
        # self.avgpool = nn.AdaptiveAvgPool1d((1))
        self.fc = nn.Linear(in_features=66*num_classes, out_features=num_classes)
        # self.softmax = nn.Softmax(dim=1)
        self.tanh = nn.Tanh()
        self.relu0 = nn.ReLU()
        self.relu1 = nn.ReLU()



    def forward(self, x):

        x1 = self.conv1(x)
        x1 = self.pool1(x1)

        x2 = self.conv2(x1)
        x2 = self.pool2(x2)

        x3 = self.conv3(x2)
        x3 = self.pool3(x3)

        x4 = self.conv4(x3)
        x4 = self.pool4(x4)

        angel_out = self.dropout(self.classify(x4))
        angel_out = angel_out.view(angel_out.size(0), -1)
        class_out = self.fc(angel_out)

        z2 = self.blu2(x2)
        z3 = self.blu3(x3)
        z4 = self.blu4(x4)

        y4 = self.relu0(self.deconv4(z4))
        y3 = self.relu1(self.deconv3(y4+z3))
        y2 = self.tanh(self.deconv2(y3+z2))

        return (angel_out,class_out), y2


class AconvNetcopy(nn.Module):
    def __init__(self, num_classes=18, dropout=0.25):
        super(AconvNetcopy, self).__init__()
        self.conv1 = BasicConv1D(in_channels=1, out_channels=8, kernel_size=5)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv2 = BasicConv1D(in_channels=8, out_channels=16, kernel_size=5)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv3 = BasicConv1D(in_channels=16, out_channels=32, kernel_size=5)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv4 = BasicConv1D(in_channels=32, out_channels=64, kernel_size=5)
        self.pool4 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.blu2 = BranchConv1D(in_channels=16, out_channels=16, kernel_size=5)
        self.blu3 = BranchConv1D(in_channels=32, out_channels=32, kernel_size=5)
        self.blu4 = BranchConv1D(in_channels=64, out_channels=64, kernel_size=5)

        self.deconv2 = Upsampling1D(in_channels=16, out_channels=1, scale_factor=4)
        self.deconv3 = Upsampling1D(in_channels=32, out_channels=16, scale_factor=2)
        self.deconv4 = Upsampling1D(in_channels=64, out_channels=32, scale_factor=2)

        self.dropout = nn.Dropout(p=dropout)
        self.classify = nn.Conv1d(in_channels=64, out_channels=num_classes, kernel_size=3, stride=1, padding=1)
        # self.avgpool = nn.AdaptiveAvgPool1d((1))
        self.fc = nn.Linear(in_features=66*num_classes, out_features=num_classes)
        # self.softmax = nn.Softmax(dim=1)
        self.tanh = nn.Tanh()
        self.relu0 = nn.ReLU()
        self.relu1 = nn.ReLU()


    def forward(self, x):

        x1 = self.conv1(x)
        x1 = self.pool1(x1)

        x2 = self.conv2(x1)
        x2 = self.pool2(x2)

        x3 = self.conv3(x2)
        x3 = self.pool3(x3)

        x4 = self.conv4(x3)
        x4 = self.pool4(x4)

        angel_out = self.dropout(self.classify(x4))
        angel_out = angel_out.view(angel_out.size(0), -1)
        angel_out = self.fc(angel_out)
        # angel_out = self.softmax(angel_out)

        z2 = self.blu2(x2)
        z3 = self.blu3(x3)
        z4 = self.blu4(x4)

        y4 = self.relu0(self.deconv4(z4))
        y3 = self.relu1(self.deconv3(y4+z3))
        y2 = self.tanh(self.deconv2(y3+z2))

        return (x1, x2+z2, x3+z3, x4+z4, angel_out), y2
from Bimodel import BimodelInte
class BconvNet(nn.Module):
    def __init__(self, num_classes=3, dropout=0.5, model_weights=None):
        super(BconvNet, self).__init__()

        self.model_weights = model_weights
        self.conv1 = ResBasicConv1D(in_channels=1, out_channels=8, kernel_size=5)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv2 = ResBasicConv1D(in_channels=8, out_channels=16, kernel_size=5)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv3 = ResBasicConv1D(in_channels=16, out_channels=32, kernel_size=5)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.conv4 = ResBasicConv1D(in_channels=32, out_channels=64, kernel_size=5)
        self.pool4 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.fus1 = nn.Conv1d(in_channels=16, out_channels=8, kernel_size=1, stride=1)
        self.fus2 = nn.Conv1d(in_channels=32, out_channels=16, kernel_size=1, stride=1)
        self.fus3 = nn.Conv1d(in_channels=64, out_channels=32, kernel_size=1, stride=1)
        self.fus4 = nn.Conv1d(in_channels=128, out_channels=64, kernel_size=1, stride=1)
        self.fuspool = nn.AvgPool1d(kernel_size=2, stride=2)
        self.linear3 = BimodelInte(input_dims_x=132, input_dims_y=132, output_dims=132, hidden_dims=264)
        self.linear4 = BimodelInte(input_dims_x=66, input_dims_y=66, output_dims=66, hidden_dims=132)

        self.blu2 = BranchConv1D(in_channels=16, out_channels=16, kernel_size=5)
        self.blu3 = BranchConv1D(in_channels=32, out_channels=32, kernel_size=5)
        self.blu4 = BranchConv1D(in_channels=64, out_channels=64, kernel_size=5)

        self.deconv2 = Upsampling1D(in_channels=16, out_channels=1, scale_factor=4)
        self.deconv3 = Upsampling1D(in_channels=32, out_channels=16, scale_factor=2)
        self.deconv4 = Upsampling1D(in_channels=64, out_channels=32, scale_factor=2)

        self.dropout = nn.Dropout(p=dropout)
        self.classify = nn.Conv1d(in_channels=64, out_channels=num_classes, kernel_size=3, stride=1, padding=1)
        self.fc = nn.Linear(in_features=66*num_classes, out_features=num_classes)
        # self.avgpool = nn.AdaptiveAvgPool1d((1))
        self.tanh = nn.Tanh()
        self.relu0 = nn.ReLU()
        self.relu1 = nn.ReLU()

        self.convnetA = None

        # Load pre-trained weights from ConvNetA
        if self.model_weights is not None:
            convnetA = AconvNetcopy(num_classes=3)
            convnetA.eval()
            convnetA.load_state_dict(torch.load(self.model_weights))
            self.convnetA = convnetA
            # Freeze ConvNetA parameters
            for param in self.convnetA.parameters():
                param.requires_grad = False

    def forward(self, x):
        x1_a, x2_a, x3_a, x4_a, angel_out_a, y2_a = None, None, None, None, None, None
        with torch.no_grad():
            if self.convnetA is not None:
                (x1_a, x2_a, x3_a, x4_a, angel_out_a), y2_a = self.convnetA(x)
                x1_att = self.fuspool(y2_a)
                x2_att = self.fuspool(x1_att)
                x3_att = self.fuspool(x2_att)
                x4_att = self.fuspool(x3_att)
                x1_a, x2_a, x3_a, x4_a = x1_a*x1_att, x2_a*x2_att, x3_a*x3_att, x4_a*x4_att
        x1 = self.conv1(x)
        x1 = self.pool1(x1)
        # x1 = self.fusion(x1, x1_a)

        x2 = self.conv2(x1)
        x2 = self.pool2(x2)
        #x2 = self.fusion(x2, x2_a)

        x3 = self.conv3(x2)
        x3 = self.pool3(x3)
        #x3 = self.fusion(x3, x3_a,self.linear3)

        x4 = self.conv4(x3)
        x4 = self.pool4(x4)
        x4 = self.fusion(x4, x4_a,self.linear4)

        fea_out = self.classify(self.dropout(x4))
        fea_out = fea_out.view(fea_out.size(0), -1)
        class_out = self.fc(fea_out)

        z2 = self.blu2(x2)
        z3 = self.blu3(x3)
        z4 = self.blu4(x4)

        y4 = self.relu0(self.deconv4(z4))
        y3 = self.relu1(self.deconv3(y4 + z3))
        y2 = self.tanh(self.deconv2(y3 + z2))

        return fea_out, class_out

    def fusion(self, x, y,z=None):
        if y is not None:
            xys = x*(1+0.5*y)
            return xys
        elif y is None:
            return x
    def fusion0(self, x, y, linear=None):
        if y is not None and linear is not None:
            xys = linear(x, y)
            return xys
        elif y is None:
            return x
# from torch.utils.tensorboard import SummaryWriter
#
# net = AconvNet()
# # 为了可视化网络，我们需要给网络一个虚拟输入
# # 假设你的网络需要的输入是 [10, 1, 100]
# dummy_input = torch.randn(6, 1, 1600)
#
# # 实例化 SummaryWriter
# writer = SummaryWriter('runs/aconvnet_graph')
#
# # 将模型和虚拟输入加入到 writer
# writer.add_graph(net, dummy_input)
#
# # 关闭 writer
# writer.close()


# x = torch.rand((6, 1, 1056))
# model = BconvNet(num_classes=3)
# y = model(x)
# print(1)

