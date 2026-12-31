import torch
from torch import nn
from torch.nn import functional as F



class Spatial_Attention(nn.Module):
    def __init__(self):
        super(Spatial_Attention, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=2, out_channels=1, kernel_size=5, stride=1, padding=(5-1)//2, dilation=1, groups=1, bias=False)

    def forward(self, input):
        input_avg = torch.mean(input, 1).unsqueeze(1)
        input_max = torch.max(input, 1)[0].unsqueeze(1)
        input_a_m = torch.cat((input_max, input_avg), dim=1)
        output1 = self.conv1(input_a_m)
        sp = torch.sigmoid(output1)
        return sp

class My_Skff(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(My_Skff, self).__init__()
        self.conv1 = nn.Sequential()
        self.conv1.add_module('conv', nn.Conv2d(in_channel, out_channel, 1, 1, 0))
        self.conv1.add_module('relu', nn.LeakyReLU())
        self.conv2 = nn.Conv2d(out_channel, in_channel, 1, 1, 0)
        self.conv3 = nn.Conv2d(out_channel, in_channel, 1, 1, 0)

    def forward(self, input1, input2):
        input_d = input1 + input2
        out_put = F.adaptive_avg_pool2d(input_d, (1, 1))
        out_put = self.conv1(out_put)
        out_put1 = self.conv2(out_put)
        out_put2 = self.conv3(out_put)
        out_put1 = input1 * F.softmax(out_put1, dim=1)
        out_put2 = input2 * F.softmax(out_put2, dim=1)
        return out_put1 + out_put2


class ECAAttention1(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=(kernel_size-1)//2)

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.conv(y.unsqueeze(-1).transpose(1,2))
        y = y.transpose(1,2).unsqueeze(-1)
        return y.sigmoid()
