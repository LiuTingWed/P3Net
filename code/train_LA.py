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
from torch.nn import BCEWithLogitsLoss
from torch.nn.modules.loss import CrossEntropyLoss
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import make_grid
from tqdm import tqdm

from dataloaders import utils
from dataloaders.la_heart import LAHeart, RandomCrop, CenterCrop, RandomRotFlip, ToTensor, TwoStreamBatchSampler
from networks.net_factory_3d import net_factory_3d
from utils import losses, metrics, ramps
from val_3D import test_all_case_LA

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default='../data/2018LA_Seg_Training Set', help='Name of Experiment')
parser.add_argument('--exp', type=str,
                    default='2018LA_Seg_Training Set_Mean_Teacher', help='experiment_name')
parser.add_argument('--model', type=str,
                    default='unet_3D', help='model_name')
parser.add_argument('--max_iterations', type=int,
                    default=30000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=4,
                    help='batch_size per gpu')
parser.add_argument('--deterministic', type=int,  default=1,
                    help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=3e-4,
                    help='segmentation network learning rate')
parser.add_argument('--patch_size', type=list,  default=[112, 112, 80],
                    help='patch size of network input')
parser.add_argument('--seed', type=int,  default=1337, help='random seed')
parser.add_argument('--num_classes', type=int, default=2,
                    help='output channel of network')

# label and unlabel
parser.add_argument('--labeled_bs', type=int, default=2,
                    help='labeled_batch_size per gpu')
parser.add_argument('--labeled_num', type=int, default=8,
                    help='labeled data')
# costs
parser.add_argument('--ema_decay', type=float,  default=0.99, help='ema_decay')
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

def select_pseudo(output, output_1, label):
    output
    output_1
    output_fusion = output * output_1
    output_fusion = torch.softmax(output_fusion, dim=1)

    P0 = torch.argmax(torch.softmax(output, dim=1), dim=1).squeeze(0)
    P1 = torch.argmax(torch.softmax(output_1, dim=1), dim=1).squeeze(0)
    P2 = torch.argmax(torch.softmax(output_fusion, dim=1), dim=1).squeeze(0)

    batch_size, length,height, width = P0.size()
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
    out_max_class = max_values_output_discrepancy[:, 0, :, :,:] + max_values_output_fusion_discrepancy[:, 1, :, :,:]
    out_max2_class = max_values_output_discrepancy[:, 1, :, :,:] + max_values_output_fusion_discrepancy[:, 0, :, :,:]

    class_class2 = ((max_indices_output_discrepancy[:, 0, :, :,:]) == (
        max_indices_output_fusion_discrepancy[:, 1, :, :,:])) & (
                           (max_indices_output_discrepancy[:, 1, :, :,:]) == (
                       max_indices_output_fusion_discrepancy[:, 0, :, :,:]))
    select = torch.abs(out_max_class - out_max2_class)

    select_discrepancy = discrepancy & class_class2
    flat_select = select[class_class2]
    min_value, min_index = torch.topk(flat_select, num_min_values, largest=False)
    original_index = torch.nonzero(class_class2)
    original_index = original_index[min_index]
    mask = torch.zeros(batch_size,length ,height, width).cuda()
    mask = mask.view(batch_size, -1)

    original_index0, original_index1, original_index2,original_index3 = original_index[:, 0], original_index[:, 1], original_index[:, 2], original_index[:, 3]
    idx = original_index0 * length * height * width + original_index1 * height *width + original_index2 * width + original_index3
    mask.view(-1)[idx] = 1
    mask = mask.view(batch_size, length,height,width)
    P_fusion = P0 * (1 - mask) + P2 * mask
    num_P0 = (P0 != label).sum()
    num_P_fusion = (P_fusion != label).sum()
    return P_fusion, num_P0, num_P_fusion

def get_current_consistency_weight(epoch):
    # Consistency ramp-up from https://arxiv.org/abs/1610.02242
    return args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)


def update_ema_variables(model, ema_model, alpha, global_step):
    # Use the true average until the exponential average is more correct
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(1 - alpha, param.data)

def generate_mask(img, num):
    batch_size, channel, img_z,img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3], img.shape[4]
    loss_mask = torch.ones(batch_size,img_z, img_x, img_y).cuda()
    mask = torch.ones(img_z,img_x, img_y).cuda()
    patch_z,patch_x, patch_y = int(img_z * num),int(img_x * num), int(img_y * num)
    w = np.random.randint(0, img_x - patch_x)
    h = np.random.randint(0, img_y - patch_y)
    l = np.random.randint(0, img_z - patch_z)
    mask[l:l+patch_z,w:w + patch_x, h:h + patch_y] = 0
    loss_mask[:,l:l+patch_z, w:w + patch_x, h:h + patch_y] = 0
    return mask.long(), loss_mask.long()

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
    train_data_path = args.root_path
    batch_size = args.batch_size
    max_iterations = args.max_iterations
    num_classes = args.num_classes
    patch_size = args.patch_size

    def create_model(ema=False):
        # Network definition
        net = net_factory_3d(net_type=args.model, in_chns=1, class_num=num_classes)
        model = net.cuda()
        if ema:
            for param in model.parameters():
                param.detach_()
        return model

    model = create_model()
    ema_model = create_model(ema=True)

    db_train = LAHeart(base_dir=train_data_path,
                       split='train',
                       transform = transforms.Compose([
                          RandomRotFlip(),
                          RandomCrop(patch_size),
                          ToTensor(),
                          ]))

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    labeled_idxs = list(range(0, args.labeled_num))
    unlabeled_idxs = list(range(args.labeled_num, 80))
    batch_sampler = TwoStreamBatchSampler(
        labeled_idxs, unlabeled_idxs, batch_size, batch_size-args.labeled_bs)

    trainloader = DataLoader(db_train, batch_sampler=batch_sampler,
                             num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)

    model.train()
    ema_model.train()

    optimizer = AdamW(model.parameters(), lr=base_lr, weight_decay=0.0001)

    ce_loss = CrossEntropyLoss()
    dice_loss = losses.DiceLoss(2)

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("{} iterations per epoch".format(len(trainloader)))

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
                u_loss_dice = dice_loss(outputs_soft[:args.labeled_bs], pseudo.unsqueeze(1))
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
            writer.add_scalar('loss/loss', loss, iter_num)

            if iter_num % 20 == 0:
                image = volume_batch[0, 0:1, :, :, 20:61:10].permute(
                    3, 0, 1, 2).repeat(1, 3, 1, 1)
                grid_image = make_grid(image, 5, normalize=True)
                writer.add_image('train/Image', grid_image, iter_num)

                image = outputs_soft[0, 1:2, :, :, 20:61:10].permute(
                    3, 0, 1, 2).repeat(1, 3, 1, 1)
                grid_image = make_grid(image, 5, normalize=False)
                writer.add_image('train/Predicted_label',
                                 grid_image, iter_num)

                image = label_batch[0, :, :, 20:61:10].unsqueeze(
                    0).permute(3, 0, 1, 2).repeat(1, 3, 1, 1)
                grid_image = make_grid(image, 5, normalize=False)
                writer.add_image('train/Groundtruth_label',
                                 grid_image, iter_num)

            if iter_num > 0 and iter_num % 200 == 0:
                model.eval()
                avg_metric = test_all_case_LA(
                    model, args.root_path, test_list="test.list", num_classes=2, patch_size=args.patch_size,
                    stride_xy=18, stride_z=4)
                if avg_metric[:, 0].mean() > best_performance:
                    best_performance = avg_metric[:, 0].mean()
                    save_mode_path = os.path.join(snapshot_path,
                                                  'iter_{}_dice_{}.pth'.format(
                                                      iter_num, round(best_performance, 4)))
                    save_best = os.path.join(snapshot_path,
                                             '{}_best_model.pth'.format(args.model))
                    # torch.save(model.state_dict(), save_mode_path)
                    # torch.save(model.state_dict(), save_best)
                    save_net_opt(model, optimizer, save_mode_path)
                    save_net_opt(model, optimizer, save_best)

                writer.add_scalar('info/val_dice_score',
                                  avg_metric[0, 0], iter_num)
                writer.add_scalar('info/val_hd95',
                                  avg_metric[0, 1], iter_num)
                writer.add_scalar('info/val_asd',
                                  avg_metric[0, 2], iter_num)
                writer.add_scalar('info/val_jc',
                                  avg_metric[0, 3], iter_num)

                logging.info(
                    'iteration %d : dice_score : %f hd95 : %f asd : %f jc : %f' % (iter_num, avg_metric[0, 0].mean(), avg_metric[0, 1].mean(),avg_metric[0,2].mean(),avg_metric[0,3].mean()))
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
    train_data_path = args.root_path
    num_classes = args.num_classes
    batch_size = args.batch_size
    max_iterations = args.max_iterations
    max_iterations = 90000
    patch_size = args.patch_size
    C1 = args.C1
    C2 = args.C2
    K = args.K
    counter_i = 15000
    counter_j = 1
    counter_k = 0

    pre_trained_model = os.path.join(snapshot_path, '{}_best_model.pth'.format(args.model))

    def create_model(ema=False):
        # Network definition
        net = net_factory_3d(net_type=args.model, in_chns=1, class_num=num_classes)
        model = net.cuda()
        if ema:
            for param in model.parameters():
                param.detach_()
        return model

    model = create_model()
    ema_model = create_model(ema=True)

    db_train = LAHeart(base_dir=train_data_path,
                       split='train',
                       transform=transforms.Compose([
                           RandomRotFlip(),
                           RandomCrop(patch_size),
                           ToTensor(),
                       ]))

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    labeled_idxs = list(range(0, args.labeled_num))
    unlabeled_idxs = list(range(args.labeled_num, 80))
    batch_sampler = TwoStreamBatchSampler(
        labeled_idxs, unlabeled_idxs, batch_size, batch_size - args.labeled_bs)

    trainloader = DataLoader(db_train, batch_sampler=batch_sampler,
                             num_workers=4, pin_memory=True, worker_init_fn=worker_init_fn)

    model.train()
    ema_model.train()

    optimizer = AdamW(model.parameters(), lr=base_lr, weight_decay=0.0001)

    load_net(ema_model, pre_trained_model)
    load_net_opt(model, optimizer, pre_trained_model)

    dice_loss = losses.DiceLoss_V1_3D(num_classes)

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("{} iterations per epoch".format(len(trainloader)))

    iter_num = 15000
    max_epoch = max_iterations // len(trainloader) + 1
    best_performance = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)
    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):

            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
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
            with torch.no_grad():
                outputs_soft = torch.softmax(outputs,dim=1)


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
                image = images[0, 0:1, :, :, 20:61:10].permute(
                    3, 0, 1, 2).repeat(1, 3, 1, 1)
                grid_image = make_grid(image, 5, normalize=True)
                writer.add_image('train/Image', grid_image, iter_num)

                image = outputs_soft[0, 1:2, :, :, 20:61:10].permute(
                    3, 0, 1, 2).repeat(1, 3, 1, 1)
                grid_image = make_grid(image, 5, normalize=False)
                writer.add_image('train/Predicted_label',
                                 grid_image, iter_num)

                image = ugts[0, :, :, 20:61:10].unsqueeze(
                    0).permute(3, 0, 1, 2).repeat(1, 3, 1, 1)
                grid_image = make_grid(image, 5, normalize=False)
                writer.add_image('train/Groundtruth_label',
                                 grid_image, iter_num)

            if iter_num > 0 and iter_num % 200 == 0:
                model.eval()
                avg_metric = test_all_case_LA(
                    model, args.root_path, test_list="test.list", num_classes=2, patch_size=args.patch_size,
                    stride_xy=18, stride_z=4)
                if avg_metric[:, 0].mean() > best_performance:
                    best_performance = avg_metric[:, 0].mean()
                    save_mode_path = os.path.join(snapshot_path,
                                                  'iter_{}_dice_{}.pth'.format(
                                                      iter_num, round(best_performance, 4)))
                    save_best = os.path.join(snapshot_path,
                                             '{}_best_model.pth'.format(args.model))
                    # torch.save(model.state_dict(), save_mode_path)
                    # torch.save(model.state_dict(), save_best)
                    save_net_opt(model, optimizer, save_mode_path)
                    save_net_opt(model, optimizer, save_best)

                writer.add_scalar('info/val_dice_score',
                                  avg_metric[0, 0], iter_num)
                writer.add_scalar('info/val_hd95',
                                  avg_metric[0, 1], iter_num)
                writer.add_scalar('info/val_asd',
                                  avg_metric[0, 2], iter_num)
                writer.add_scalar('info/val_jc',
                                  avg_metric[0, 3], iter_num)

                logging.info(
                    'iteration %d : dice_score : %f hd95 : %f asd : %f jc : %f' % (
                    iter_num, avg_metric[0, 0].mean(), avg_metric[0, 1].mean(), avg_metric[0, 2].mean(),
                    avg_metric[0, 3].mean()))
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

    logging.basicConfig(filename=snapshot_path+"/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    train(args, snapshot_path)
    time.sleep(20)
    train_1(args, snapshot_path)
