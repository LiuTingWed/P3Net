import argparse
import logging
import os
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tensorboardX import SummaryWriter
# from torch.utils.tensorboard import SummaryWriter
from torch.nn import BCEWithLogitsLoss
from torch.nn.modules.loss import CrossEntropyLoss
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import make_grid
from tqdm import tqdm

from dataloaders import utils
from dataloaders.dataset import (BaseDataSets, RandomGenerator,
                                 TwoStreamBatchSampler)
from networks.net_factory import net_factory
from utils import losses, metrics, ramps
from val_2D import test_single_volume
from copy import deepcopy

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default='../data/ACDC', help='dataset root path')
parser.add_argument('--exp', type=str,
                    default='ACDC/P3Net', help='experiment_name')
parser.add_argument('--model', type=str,
                    default='unet', help='model_name')
parser.add_argument('--max_iterations', type=int,
                    default=30000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=16,
                    help='batch_size per gpu')
parser.add_argument('--deterministic', type=int, default=1,
                    help='whether use deterministic training')
parser.add_argument('--base_lr', type=float, default=3e-4,
                    help='segmentation network learning rate')
parser.add_argument('--patch_size', type=list, default=[256, 256],
                    help='patch size of network input')
parser.add_argument('--seed', type=int, default=1337, help='random seed')
parser.add_argument('--num_classes', type=int, default=4,
                    help='output channel of network')

# label and unlabel
parser.add_argument('--labeled_bs', type=int, default=8,
                    help='labeled_batch_size per gpu')
parser.add_argument('--labeled_num', type=int, default=3,
                    help='labeled data')
# costs
parser.add_argument('--ema_decay', type=float, default=0.99, help='ema_decay')
parser.add_argument('--consistency_type', type=str,
                    default="mse", help='consistency_type')
parser.add_argument('--consistency', type=float,
                    default=0.1, help='consistency')
parser.add_argument('--consistency_rampup', type=float,
                    default=200.0, help='consistency_rampup')
parser.add_argument('--C1', type=int,
                    default=15000, help='Ebbinghaus.C1')
parser.add_argument('--C2', type=int,
                    default=2, help='Ebbinghaus.C2')
parser.add_argument('--K', type=float,
                    default=0.4, help='Ebbinghaus.K')

args = parser.parse_args()

os.environ['CUDA_VISIBLE_DEVICES'] = "0"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def entropy_calculate(out_main):#(b,c,h,w)
    entropy_all = 0
    for i in range(5):
        noise = torch.clamp(torch.randn_like(out_main) * 0.05*i, -0.05*i, 0.05*i)
        probabilities = F.softmax(out_main+noise, dim=1)
        entropy = -torch.sum(probabilities * torch.log(probabilities + 1e-9), dim=1)
        entropy = torch.mean(entropy,dim=(1,2))
        entropy = entropy.cpu().detach().numpy()
        entropy_all += entropy

        return entropy_all/5

def select_pseudo(output, output_1, label):
    output
    output_1
    output_fusion = output * output_1
    output_fusion = torch.softmax(output_fusion, dim=1)

    P0 = torch.argmax(torch.softmax(output, dim=1), dim=1).squeeze(0)
    P1 = torch.argmax(torch.softmax(output_1, dim=1), dim=1).squeeze(0)
    P2 = torch.argmax(torch.softmax(output_fusion, dim=1), dim=1).squeeze(0)

    batch_size, height, width = P0.size()
    num_min_values = int(0.1 * ((P0 != P2).sum()))
    discrepancy = (P2 != P0)
    discrepancy_mask = torch.zeros_like(discrepancy).long()
    discrepancy_mask[discrepancy] = 1
    discrepancy_mask = discrepancy_mask.unsqueeze(dim=1)
    output_discrepancy = discrepancy_mask * output
    output_fusion_discrepancy = discrepancy_mask * output_fusion
    max_values_output_discrepancy, max_indices_output_discrepancy = torch.topk(output_discrepancy, k=2, dim=1)
    max_values_output_fusion_discrepancy, max_indices_output_fusion_discrepancy = torch.topk(output_fusion_discrepancy,
                                                                                             k=2,
                                                                                             dim=1)
    out_max_class = max_values_output_discrepancy[:, 0, :, :] + max_values_output_fusion_discrepancy[:, 1, :, :]
    out_max2_class = max_values_output_discrepancy[:, 1, :, :] + max_values_output_fusion_discrepancy[:, 0, :, :]

    class_class2 = ((max_indices_output_discrepancy[:, 0, :, :]) == (
        max_indices_output_fusion_discrepancy[:, 1, :, :])) & (
                           (max_indices_output_discrepancy[:, 1, :, :]) == (
                       max_indices_output_fusion_discrepancy[:, 0, :, :]))
    select = torch.abs(out_max_class - out_max2_class)
    if class_class2.sum()<num_min_values:
        num_min_values = class_class2.sum()-1

    select_discrepancy = discrepancy & class_class2
    flat_select = select[class_class2]
    min_value, min_index = torch.topk(flat_select, num_min_values, largest=False)
    original_index = torch.nonzero(class_class2)
    original_index = original_index[min_index]
    mask = torch.zeros(batch_size, height, width).cuda()
    mask = mask.view(batch_size, -1)

    original_index0, original_index1, original_index2 = original_index[:, 0], original_index[:, 1], original_index[:, 2]
    idx = original_index0 * 256 * 256 + original_index1 * 256 + original_index2
    mask.view(-1)[idx] = 1
    mask = mask.view(batch_size, width, height)
    P_fusion = P0 * (1 - mask) + P2 * mask
    num_P0 = (P0 != label).sum()
    num_P_fusion = (P_fusion != label).sum()
    return P_fusion, num_P0, num_P_fusion


def patients_to_slices(dataset, patiens_num):
    ref_dict = None
    if "ACDC" in dataset:
        ref_dict = {"3": 68, "7": 136,
                    "14": 256, "21": 396, "28": 512, "35": 664, "140": 1312}
    elif "Prostate":
        ref_dict = {"2": 27, "4": 53, "8": 120,
                    "12": 179, "16": 256, "21": 312, "42": 623}
    else:
        print("Error")
    return ref_dict[str(patiens_num)]


def get_current_consistency_weight(epoch):
    # Consistency ramp-up from https://arxiv.org/abs/1610.02242
    return args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)


def update_ema_variables(model, ema_model, alpha, global_step):
    # Use the true average until the exponential average is more correct
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(1 - alpha, param.data)


def random_sample(num, num_groups):
    all_indexes = list(range(num))
    groups = [[] for _ in range(num_groups)]
    # 随机分组
    while all_indexes:
        # 从列表中随机选择一部分索引
        random_indexes = random.sample(all_indexes, min(len(all_indexes), num_groups))
        # 将选取的索引分配到相应的组中
        for idx in random_indexes:
            group_idx = idx % num_groups
            groups[group_idx].append(idx)
            all_indexes.remove(idx)
    return groups


def generate_mask(img, num):
    batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
    loss_mask = torch.ones(batch_size, img_x, img_y).cuda()
    mask = torch.ones(img_x, img_y).cuda()
    patch_x, patch_y = int(img_x * num), int(img_y * num)
    w = np.random.randint(0, img_x - patch_x)
    h = np.random.randint(0, img_y - patch_y)
    mask[w:w + patch_x, h:h + patch_y] = 0
    loss_mask[:, w:w + patch_x, h:h + patch_y] = 0
    return mask.long(), loss_mask.long()


def generate_mask_V1(img, num):
    if num < 0.04:
        channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2]
        mask_2 = torch.zeros(img_x, img_y).cuda()
        patch_x, patch_y = int(img_x * num), int(img_y * num)
        w = np.random.randint(0, img_x - patch_x)
        h = np.random.randint(0, img_y - patch_y)
        patch_x, patch_y = int(img_x * num), int(img_y * num)
        mask_2[w:w + patch_x, h:h + patch_y] = 1
    else:
        channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2]
        mask = torch.zeros(channel, img_x, img_y)
        mask[img > 0.5] = 1
        patch_x, patch_y = int(img_x * num), int(img_y * num)
        w = np.random.randint(0, img_x - patch_x)
        h = np.random.randint(0, img_y - patch_y)

        h0_max = torch.zeros(channel).long()
        h0_min = torch.ones(channel).long()
        w0_max = torch.zeros(channel).long()
        w0_min = torch.ones(channel).long()

        mask_2 = torch.zeros(channel, img_x, img_y)

        for b in range(channel):
            fg_mask_pre = mask[b] == 1
            if fg_mask_pre.sum() <= 0:
                h0_max[b] = img_x // 2 + img_x // 4
                h0_min[b] = img_x // 2 - img_x // 4
                w0_max[b] = img_x // 2 + img_x // 4
                w0_min[b] = img_x // 2 - img_x // 4

            else:
                idx_pre = torch.where(fg_mask_pre)
                h0 = idx_pre[0]
                w0 = idx_pre[1]
                h0_max[b] = h0.max().item()
                h0_min[b] = h0.min().item()
                w0_max[b] = w0.max().item()
                w0_min[b] = w0.min().item()

            h_w_max =max(max((h0_max[b] - h0_min[b]),(w0_max[b] - w0_min[b])),5)
            mask_1 = mask[b][h0_min[b]:h0_min[b]+h_w_max,w0_min[b]:w0_min[b]+h_w_max]



            fg_mask_scaled = (F.interpolate(mask_1.unsqueeze(0).unsqueeze(0), size=(patch_x,patch_y),
                                            mode='nearest')).squeeze().squeeze()
            mask_2[b][w:w + patch_x, h:h + patch_y] = fg_mask_scaled

        mask_2 = 1 - mask_2
    return mask_2.long(),1-mask_2.sum()/(channel*img_x*img_y)

def generate_mask_V2(img, num):
    if num < 0.04:
        channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2]
        mask_2 = torch.zeros(img_x, img_y).cuda()
        patch_x, patch_y = int(img_x * num), int(img_y * num)
        w = np.random.randint(0, img_x - patch_x)
        h = np.random.randint(0, img_y - patch_y)
        patch_x, patch_y = int(img_x * num), int(img_y * num)
        mask_2[w:w + patch_x, h:h + patch_y] = 1
    else:
        channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2]
        mask = torch.zeros(channel, img_x, img_y)
        mask[img > 0.5] = 1
        patch_x, patch_y = int(img_x * num), int(img_y * num)
        w = np.random.randint(0, img_x - patch_x)
        h = np.random.randint(0, img_y - patch_y)

        mask=img.sum(dim=0)
        mask[mask>0]=1
        fg_mask_pre = mask == 1
        idx_pre = torch.where(fg_mask_pre)
        idx_pre = torch.where(fg_mask_pre)
        h0 = idx_pre[0]
        w0 = idx_pre[1]
        h0_max = h0.max().item()
        h0_min = h0.min().item()
        w0_max = w0.max().item()
        w0_min = w0.min().item()

        mask_2 = torch.zeros(img_x, img_y)

        h_w_max =min((h0_max - h0_min),(w0_max - w0_min))
        mask_1 = mask[h0_min:h0_min + h_w_max, w0_min:w0_min + h_w_max].float()
        fg_mask_scaled = (F.interpolate(mask_1.unsqueeze(0).unsqueeze(0), size=(patch_x,patch_y),mode='nearest')).squeeze().squeeze()

        mask_2[w:w + patch_x, h:h + patch_y] = fg_mask_scaled
        mask_2 = 1 - mask_2
        mask_2 = mask_2.unsqueeze(0).expand(8, -1, -1)

    return mask_2.long(),1-mask_2.sum()/(channel*img_x*img_y)


def load_net(net, path):
    state = torch.load(str(path))
    net.load_state_dict(state['net'])


def load_net_opt(net, optimizer, path):
    state = torch.load(str(path))
    net.load_state_dict(state['net'])
    optimizer.load_state_dict(state['opt'])


def save_net_opt(net, optimizer, path):
    state = {
        'net': net.state_dict(),
        'opt': optimizer.state_dict(),
    }
    torch.save(state, str(path))


def train(args, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size
    max_iterations = args.max_iterations

    def create_model(ema=False):
        # Network definition
        model = net_factory(net_type=args.model, in_chns=1,
                            class_num=num_classes)
        if ema:
            for param in model.parameters():
                param.detach_()
        return model

    model = create_model()
    ema_model = create_model(ema=True)

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    db_train = BaseDataSets(base_dir=args.root_path, split="train", num=None, transform=transforms.Compose([
        RandomGenerator(args.patch_size)
    ]))
    db_val = BaseDataSets(base_dir=args.root_path, split="val")
    db_test = BaseDataSets(base_dir=args.root_path, split="test")

    total_slices = len(db_train)
    labeled_slice = patients_to_slices(args.root_path, args.labeled_num)
    print("Total silices is: {}, labeled slices is: {}".format(
        total_slices, labeled_slice))
    labeled_idxs = list(range(0, labeled_slice))
    unlabeled_idxs = list(range(labeled_slice, total_slices))
    batch_sampler = TwoStreamBatchSampler(
        labeled_idxs, unlabeled_idxs, batch_size, batch_size - args.labeled_bs)

    trainloader = DataLoader(db_train, batch_sampler=batch_sampler,
                             num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)

    model.train()

    valloader = DataLoader(db_val, batch_size=1, shuffle=False,
                           num_workers=1)

    testloader = DataLoader(db_test, batch_size=1, shuffle=False,
                            num_workers=1)

    # optimizer = optim.SGD(model.parameters(), lr=base_lr,
    #                       momentum=0.9, weight_decay=0.0001)
    optimizer = AdamW(model.parameters(), lr=base_lr, weight_decay=0.0001)
    ce_loss = CrossEntropyLoss()
    dice_loss = losses.DiceLoss(num_classes)

    h, w = args.patch_size[0] // 16, args.patch_size[1] // 16
    s = h

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("{} iterations per epoch".format(len(trainloader)))

    metric_data=[]

    iter_num = 0
    max_epoch = max_iterations // len(trainloader) + 1
    best_performance = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)
    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):

            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()

            unlabeled_volume_batch = volume_batch[args.labeled_bs:]

            noise = torch.clamp(torch.randn_like(
                unlabeled_volume_batch) * 0.1, -0.2, 0.2)
            ema_inputs_1 = unlabeled_volume_batch + noise

            outputs = model(volume_batch)
            outputs_soft = torch.softmax(outputs, dim=1)

            entropy=entropy_calculate(outputs)
            unlabeled_entropy = entropy[args.labeled_bs:]
            unlabeled_number = sampled_batch['idx'][args.labeled_bs:]
            unlabeled_number = unlabeled_number.cpu().numpy()
            for i in range( batch_size - args.labeled_bs):
                case_exists = any(item['idx'] == unlabeled_number[i] for item in metric_data)
                if case_exists:
                    for item in metric_data:
                        if item['idx'] == unlabeled_number[i]:
                            item['Entropy'] = unlabeled_entropy[i]
                else:
                    metric_data.append({'idx': unlabeled_number[i],'Entropy': unlabeled_entropy[i]})

            print(len(metric_data)) 

            # outputs_noise = model(input)
            # outputs_noise_soft = torch.softmax(outputs_noise, dim=1)

            with torch.no_grad():
                ema_output_1 = ema_model(ema_inputs_1)
                ema_output_soft_1 = torch.softmax(ema_output_1, dim=1)
                ema_output = ema_model(volume_batch)
                ema_output_soft = torch.softmax(ema_output, dim=1)

            pseudo, num_P0, num_P_fusion = select_pseudo(ema_output_soft[args.labeled_bs:], ema_output_soft_1,
                                                         label_batch[args.labeled_bs:])

            loss_ce = ce_loss(outputs[:args.labeled_bs],
                              label_batch[:][:args.labeled_bs].long())
            loss_dice = dice_loss(
                outputs_soft[:args.labeled_bs], label_batch[:args.labeled_bs].unsqueeze(1))
            supervised_loss = 0.5 * (loss_dice + loss_ce)

            consistency_weight = get_current_consistency_weight(iter_num // 150)
            if iter_num < 1000:
                consistency_loss = 0.0
                conloss = 0.0
            else:
                u_loss_ce = ce_loss(outputs[args.labeled_bs:], pseudo.long())
                u_loss_dice = dice_loss(outputs_soft[args.labeled_bs:], pseudo.unsqueeze(1))
                consistency_loss = (u_loss_ce + u_loss_dice) / 2

            loss = supervised_loss + consistency_weight * consistency_loss  # +conloss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_ema_variables(model, ema_model, args.ema_decay, iter_num)

            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num = iter_num + 1

            writer.add_scalar('num_P', num_P0, iter_num)
            writer.add_scalar('num_P_fusion', num_P_fusion, iter_num)

            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/loss_ce', loss_ce, iter_num)
            writer.add_scalar('info/loss_dice', loss_dice, iter_num)
            writer.add_scalar('info/consistency_loss',
                              consistency_loss, iter_num)
            writer.add_scalar('info/consistency_weight',
                              consistency_weight, iter_num)

            logging.info(
                'iteration %d : loss : %f, loss_ce: %f, loss_dice: %f' %
                (iter_num, loss.item(), loss_ce.item(), loss_dice.item()))

            if iter_num % 20 == 0:
                image = volume_batch[1, 0:1, :, :]
                writer.add_image('train/Image', image, iter_num)
                outputs = torch.argmax(torch.softmax(
                    outputs, dim=1), dim=1, keepdim=True)
                writer.add_image('train/Prediction',
                                 outputs[1, ...] * 50, iter_num)
                labs = label_batch[1, ...].unsqueeze(0) * 50
                writer.add_image('train/GroundTruth', labs, iter_num)

            if iter_num > 0 and iter_num % 200 == 0:
                model.eval()
                metric_list = 0.0
                for i_batch, sampled_batch in enumerate(testloader):
                    metric_i = test_single_volume(
                        sampled_batch["image"], sampled_batch["label"], model, classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_test)
                for class_i in range(num_classes - 1):
                    writer.add_scalar('info/test_{}_dice'.format(class_i + 1),
                                      metric_list[class_i, 0], iter_num)
                    writer.add_scalar('info/tset_{}_hd95'.format(class_i + 1),
                                      metric_list[class_i, 1], iter_num)
                    writer.add_scalar('info/tset_{}_asd'.format(class_i + 1),
                                      metric_list[class_i, 2], iter_num)

                performance = np.mean(metric_list, axis=0)[0]
                mean_hd95 = np.mean(metric_list, axis=0)[1]
                mean_asd = np.mean(metric_list, axis=0)[2]
                jc = np.mean(metric_list, axis=0)[3]

                writer.add_scalar('info/test_mean_dice', performance, iter_num)
                writer.add_scalar('info/test_mean_hd95', mean_hd95, iter_num)
                writer.add_scalar('info/test_mean_asd', mean_asd, iter_num)
                writer.add_scalar('info/test_jc', jc, iter_num)

                if performance > best_performance:
                    best_performance = performance
                    save_mode_path = os.path.join(snapshot_path,
                                                  'iter_{}_dice_{}.pth'.format(
                                                      iter_num, round(best_performance, 4)))
                    save_best = os.path.join(snapshot_path,
                                             '{}_best_model.pth'.format(args.model))
                    # torch.save(model.state_dict(), save_mode_path)
                    # torch.save(model.state_dict(), save_best)
                    save_net_opt(model, optimizer, save_mode_path)
                    save_net_opt(model, optimizer, save_best)

                logging.info(
                    'iteration %d : mean_dice : %f mean_hd95 : %f mean_asd : %f ' % (
                    iter_num, performance, mean_hd95, mean_asd))
                model.train()

            if iter_num % 3000 == 0:
                save_mode_path = os.path.join(
                    snapshot_path, 'iter_' + str(iter_num) + '.pth')
                torch.save(model.state_dict(), save_mode_path)
                logging.info("save model to {}".format(save_mode_path))

            if iter_num >= max_iterations or iter_num >= 15000:
                break
        if iter_num >= max_iterations or iter_num >= 15000:
            iterator.close()
            break
    writer.close()
    return "Training Finished!"


def train_1(args, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size
    max_iterations = args.max_iterations
    max_iterations = 90000
    C1 = args.C1
    C2 = args.C2
    K = args.K
    counter_i = 15000
    counter_j = 1
    counter_k = 0

    pre_trained_model = os.path.join(snapshot_path, '{}_best_model.pth'.format(args.model))

    def create_model(ema=False):
        # Network definition
        model = net_factory(net_type=args.model, in_chns=1,
                            class_num=num_classes)
        if ema:
            for param in model.parameters():
                param.detach_()
        return model

    model = create_model()
    ema_model = create_model(ema=True)

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    db_train = BaseDataSets(base_dir=args.root_path, split="train", num=None, transform=transforms.Compose([
        RandomGenerator(args.patch_size)
    ]))
    db_val = BaseDataSets(base_dir=args.root_path, split="val")
    db_test = BaseDataSets(base_dir=args.root_path, split="test")

    total_slices = len(db_train)
    labeled_slice = patients_to_slices(args.root_path, args.labeled_num)
    print("Total silices is: {}, labeled slices is: {}".format(
        total_slices, labeled_slice))
    labeled_idxs = list(range(0, labeled_slice))
    unlabeled_idxs = list(range(labeled_slice, total_slices))
    batch_sampler = TwoStreamBatchSampler(
        labeled_idxs, unlabeled_idxs, batch_size, batch_size - args.labeled_bs)

    trainloader = DataLoader(db_train, batch_sampler=batch_sampler,
                             num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)

    model.train()

    valloader = DataLoader(db_val, batch_size=1, shuffle=False,
                           num_workers=1)

    testloader = DataLoader(db_test, batch_size=1, shuffle=False,
                            num_workers=1)

    # optimizer = optim.SGD(model.parameters(), lr=base_lr,
    #                       momentum=0.9, weight_decay=0.0001)
    optimizer = AdamW(model.parameters(), lr=base_lr, weight_decay=0.0001)
    load_net(ema_model, pre_trained_model)
    load_net_opt(model, optimizer, pre_trained_model)

    dice_loss = losses.DiceLoss_V1(num_classes)

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("{} iterations per epoch".format(len(trainloader)))

    iter_num = 15000
    max_epoch = max_iterations // len(trainloader) + 1
    best_performance = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)
    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):

            volume_batch, label_batch,idx = sampled_batch['image'], sampled_batch['label'],sampled_batch['idx']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()

            labeled_volume_batch = volume_batch[:args.labeled_bs]
            unlabeled_volume_batch = volume_batch[args.labeled_bs:]

            noise = torch.clamp(torch.randn_like(
                unlabeled_volume_batch) * 0.1, -0.2, 0.2)
            ema_inputs_1 = unlabeled_volume_batch + noise
            label = label_batch[:args.labeled_bs]

            with torch.no_grad():
                ema_output = ema_model(unlabeled_volume_batch)
                ema_output_sofmax = torch.softmax(ema_output, dim=1)
                ema_output_1 = ema_model(ema_inputs_1)
                ema_output_1_sofmax = torch.softmax(ema_output_1, dim=1)
                pseudo, num_P0, num_P_fusion = select_pseudo(ema_output_sofmax, ema_output_1_sofmax,
                                                             label_batch[args.labeled_bs:])
                outputs_pre = model(labeled_volume_batch)
                outputs_pre = (torch.argmax(outputs_pre, dim=1))

            # if iter_num < 30000:
            #     counter_step = counter_j * C1
            #     if counter_j<C2:
            #         if iter_num > counter_step + counter_i:
            #             counter_i = counter_i + counter_step
            #             counter_j =counter_j +1
            #     R = torch.exp(-(iter_num - counter_i) * torch.log(torch.tensor(K)) / (C1 * C2))-0.75
            #
            # elif iter_num==30000:
            #     counter_i = 30000
            #
            # elif iter_num >30000 and iter_num<60000:
            #     R = torch.exp(-(iter_num - counter_i) * torch.log(torch.tensor(K)) / (C1 * C2)*2) - 0.75
            #     counter_k =counter_k+1
            #     if counter_k>8000:
            #         counter_i = counter_i+counter_k
            #         counter_k=0
            R = 0
            if iter_num >= 15000 and iter_num <= 90000:
                R = torch.exp(-(iter_num - counter_i) * torch.log(torch.tensor(K)) / (C1 * C2) * 2) - 0.75
                counter_k = counter_k + 1
                if counter_k > 8000:
                    counter_i = counter_i + counter_k
                    counter_k = 0

            if R >= 1:
                R = 0.9999

            img_mask,  R1 = generate_mask(labeled_volume_batch, R)
            u_mask = img_mask.clone().cuda()
            img_mask = img_mask.unsqueeze(0).cuda()

            # img_mask, loss_mask = generate_mask(labeled_volume_batch, R)
            # counter_step = counter_j * C1
            # if counter_j<C2:
            #     if iter_num > counter_step + counter_i:
            #         counter_i = counter_i + counter_step
            #         counter_j =counter_j +1
            # R = torch.exp(-(iter_num - counter_i) * torch.log(torch.tensor(K)) / (C1 * C2))/4.7568
            # if R>=1.0:
            #     R=0.9999
            # img_mask, loss_mask = generate_mask(labeled_volume_batch, R)

            images = labeled_volume_batch * (1 - img_mask) + unlabeled_volume_batch * (img_mask)
            ugts = label * (1 - u_mask) + pseudo * (u_mask)
            outputs = model(images)


            loss_dice,loss_ce = dice_loss(outputs, ugts.unsqueeze(1))

            supervised_loss = 0.5 * (loss_dice + loss_ce)

            loss = supervised_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_ema_variables(model, ema_model, args.ema_decay, iter_num)

            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num = iter_num + 1

            writer.add_scalar('num_P', num_P0, iter_num)
            writer.add_scalar('num_P_fusion', num_P_fusion, iter_num)

            # writer.add_scalar('info/R1', R1, iter_num)

            # writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/R', R, iter_num)

            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/loss_ce', loss_ce, iter_num)
            writer.add_scalar('info/loss_dice', loss_dice, iter_num)

            logging.info(
                'iteration %d : loss : %f, loss_ce: %f, loss_dice: %f' %
                (iter_num, loss.item(), loss_ce.item(), loss_dice.item()))

            if iter_num % 20 == 0:
                image = images[1, 0:1, :, :]
                writer.add_image('train/Image', image, iter_num)
                outputs = torch.argmax(torch.softmax(
                    outputs, dim=1), dim=1, keepdim=True)
                writer.add_image('train/Prediction',
                                 outputs[1, ...] * 50, iter_num)
                labs = ugts[1, ...].unsqueeze(0) * 50
                writer.add_image('train/GroundTruth', labs, iter_num)

            if iter_num > 0 and iter_num % 200 == 0:
                model.eval()
                metric_list = 0.0
                for i_batch, sampled_batch in enumerate(testloader):
                    metric_i = test_single_volume(
                        sampled_batch["image"], sampled_batch["label"], model, classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_test)
                for class_i in range(num_classes - 1):
                    writer.add_scalar('info/test_{}_dice'.format(class_i + 1),
                                      metric_list[class_i, 0], iter_num)
                    writer.add_scalar('info/tset_{}_hd95'.format(class_i + 1),
                                      metric_list[class_i, 1], iter_num)
                    writer.add_scalar('info/tset_{}_asd'.format(class_i + 1),
                                      metric_list[class_i, 2], iter_num)

                performance = np.mean(metric_list, axis=0)[0]
                mean_hd95 = np.mean(metric_list, axis=0)[1]
                mean_asd = np.mean(metric_list, axis=0)[2]
                jc = np.mean(metric_list, axis=0)[3]

                writer.add_scalar('info/test_mean_dice', performance, iter_num)
                writer.add_scalar('info/test_mean_hd95', mean_hd95, iter_num)
                writer.add_scalar('info/test_mean_asd', mean_asd, iter_num)
                writer.add_scalar('info/test_jc', jc, iter_num)

                if performance > best_performance:
                    best_performance = performance
                    save_mode_path = os.path.join(snapshot_path,
                                                  'iter_{}_dice_{}.pth'.format(
                                                      iter_num, round(best_performance, 4)))
                    save_best = os.path.join(snapshot_path,
                                             '{}_best_model.pth'.format(args.model))
                    # torch.save(model.state_dict(), save_mode_path)
                    # torch.save(model.state_dict(), save_best)
                    save_net_opt(model, optimizer, save_mode_path)
                    save_net_opt(model, optimizer, save_best)

                logging.info(
                    'iteration %d : mean_dice : %f mean_hd95 : %f mean_asd : %f ' % (
                        iter_num, performance, mean_hd95, mean_asd))
                model.train()

            if iter_num % 3000 == 0:
                save_mode_path = os.path.join(
                    snapshot_path, 'iter_' + str(iter_num) + '.pth')
                torch.save(model.state_dict(), save_mode_path)
                logging.info("save model to {}".format(save_mode_path))

            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()
    return "Training Finished!"


if __name__ == "__main__":
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())

    snapshot_path = "../model/{}_{}_labeled/{}_labeled_bs{}_bs{}/{}".format(
        args.exp, args.labeled_num, args.model, args.labeled_bs, args.batch_size, timestamp)

    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)
    if os.path.exists(snapshot_path + '/code'):
        shutil.rmtree(snapshot_path + '/code')
    shutil.copytree('.', snapshot_path + '/code',
                    shutil.ignore_patterns(['.git', '__pycache__']))

    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    train(args, snapshot_path)
    time.sleep(20)
    train_1(args, snapshot_path)
