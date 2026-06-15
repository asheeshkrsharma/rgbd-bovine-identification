import torch
import torch.nn as nn
import torch.nn.parallel
import torch.utils.data
from torch.autograd import Variable
import numpy as np
import torch.nn.functional as F
from pytorch_metric_learning import miners

class STN3d(nn.Module):
    def __init__(self, channel):
        super(STN3d, self).__init__()
        self.conv1 = torch.nn.Conv1d(channel, 64, 1)
        self.conv2 = torch.nn.Conv1d(64, 128, 1)
        self.conv3 = torch.nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 9)
        self.relu = nn.ReLU()

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        batchsize = x.size()[0]
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2, keepdim=True)[0]
        
        x = x.view(-1, 1024)

        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)

        # iden = Variable(torch.from_numpy(np.array([1, 0, 0, 0, 1, 0, 0, 0, 1]).astype(np.float32))).view(1, 9).repeat(
        #     batchsize, 1)
        iden = Variable(torch.tensor([1, 0, 0, 0, 1, 0, 0, 0, 1], dtype=torch.float32).view(1, 9).repeat(batchsize, 1))
        if x.is_cuda:
            iden = iden.cuda()
        x = x + iden
        x = x.view(-1, 3, 3)
        return x


class STNkd(nn.Module):
    def __init__(self, k=64):
        super(STNkd, self).__init__()
        self.conv1 = torch.nn.Conv1d(k, 64, 1)
        self.conv2 = torch.nn.Conv1d(64, 128, 1)
        self.conv3 = torch.nn.Conv1d(128, 1024, 1)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)
        self.relu = nn.ReLU()

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

        self.k = k

    def forward(self, x):
        batchsize = x.size()[0]
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 1024)

        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)

        iden = Variable(torch.from_numpy(np.eye(self.k).flatten().astype(np.float32))).view(1, self.k * self.k).repeat(
            batchsize, 1)
        if x.is_cuda:
            iden = iden.cuda()
        x = x + iden
        x = x.view(-1, self.k, self.k)
        return x


class PointNetEncoder(nn.Module):
    def __init__(self, k=40, global_feat=True, feature_transform=True, normal_channel=True, channel=3):
        super(PointNetEncoder, self).__init__()
        self.stn = STN3d(channel)
        self.conv1 = torch.nn.Conv1d(channel, 64, 1)
        self.conv2 = torch.nn.Conv1d(64, 128, 1)
        self.conv3 = torch.nn.Conv1d(128, 1024, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.global_feat = global_feat
        self.feature_transform = feature_transform
        if self.feature_transform:
            self.fstn = STNkd(k=64)

    def forward(self, x):
        B, D, N = x.size()
        trans = self.stn(x)
        x = x.transpose(2, 1)
        if D > 3:
            feature = x[:, :, 3:]
            x = x[:, :, :3]
        x = torch.bmm(x, trans)
        if D > 3:
            x = torch.cat([x, feature], dim=2)
        x = x.transpose(2, 1)
        x = F.relu(self.bn1(self.conv1(x)))

        if self.feature_transform:
            trans_feat = self.fstn(x)
            x = x.transpose(2, 1)
            x = torch.bmm(x, trans_feat)
            x = x.transpose(2, 1)
        else:
            trans_feat = None

        pointfeat = x
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        x, idx = nn.MaxPool1d(N, return_indices=True)(x)
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 1024)
        if self.global_feat:
            return x, trans, trans_feat, idx
        else:
            x = x.view(-1, 1024, 1).repeat(1, 1, N)
            return torch.cat([x, pointfeat], 1), trans, trans_feat, idx


def feature_transform_reguliarzer(trans):
    d = trans.size()[1]
    I = torch.eye(d)[None, :, :]
    if trans.is_cuda:
        I = I.cuda()
    loss = torch.mean(torch.norm(torch.bmm(trans, trans.transpose(2, 1)) - I, dim=(1, 2)))
    return loss

class PointNet(nn.Module):
    def __init__(self, k=40, normal_channel=False):
        super(PointNet, self).__init__()
        if normal_channel:
            channel = 6
        else:
            channel = 3
            
        self.feat = PointNetEncoder(global_feat=True, feature_transform=True, channel=channel)
        self.fc1 = nn.Linear(1024, 512)
        self.embedding = nn.Linear(512, 256)
        self.softmax = nn.Linear(256, k)
        self.dropout = nn.Dropout(p=0.4)
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        self.relu = nn.ReLU()

    def forward_once(self, x):
        x, trans, trans_feat, idxMaxpool = self.feat(x)
        x = F.relu(self.bn1(self.fc1(x)))
        x_embedding = F.relu(self.bn2(self.dropout(self.embedding(x))))
        x_softmax = F.log_softmax(self.softmax(x_embedding), dim=1)
        return x_softmax, trans_feat, x_embedding, idxMaxpool

    def forward(self, x, p=None, n=None):
        x_softmax, x_trans_feat, x_embedding, idxMaxpool = self.forward_once(x)

        if n is not None and p is not None:
            n_softmax, n_trans_feat, n_embedding, idxMaxpool = self.forward_once(n)
            p_softmax, p_trans_feat, p_embedding, idxMaxpool = self.forward_once(p)
            softmax_out = torch.cat((x_softmax, p_softmax, n_softmax), 0)
            trans_feat_out = torch.cat((x_trans_feat, p_trans_feat, n_trans_feat), 0)
            return softmax_out, trans_feat_out, x_embedding, p_embedding, n_embedding

        return x_softmax, x_trans_feat, x_embedding, idxMaxpool

class get_loss(nn.Module):
    def __init__(self, _lambda=0.1, mat_diff_loss_scale=0.001, margin=0.5) -> None:
        super(get_loss, self).__init__()
        self.lambda_ = _lambda
        self.margin = margin

        # For each element in the batch, this miner will find the hardest positive
        # and hardest negative, and use those to form a single triplet.
        # So for a batch size of N, this miner will output N triplets.
        # This miner is equivalent to using miners.
        # BatchEasyHardMiner(pos_strategy="hard", neg_strategy="hard"),
        # and converting the output pairs to triplets.
        self.mine = miners.BatchHardMiner()
        self.mat_diff_loss_scale = mat_diff_loss_scale

    def forward(self, pred, target, trans_feat, x, p, n):
        # Point net classificaiton loss
        mat_diff_loss = feature_transform_reguliarzer(trans_feat)
        pointnet_cls_loss = F.nll_loss(pred, target) + mat_diff_loss * self.mat_diff_loss_scale

        # Reciprocal triplet loss with hard triplet mining
        embeddings = torch.cat((x, p, n), dim=0)
        x_idx, p_idx, n_idx = self.mine(embeddings, target)
        x, p, n = x[:, x_idx], p[:, p_idx], n[:, n_idx]
        xp_distances = (x - p).pow(2).sum(1)
        xn_distances = (x - n).pow(2).sum(1)

        loss_rt = F.relu(xp_distances - xn_distances + self.margin).sum()
        # loss_rt = (xp_distances + (1 / xn_distances)).mean()
        return pointnet_cls_loss + self.lambda_ * loss_rt, loss_rt, pointnet_cls_loss
