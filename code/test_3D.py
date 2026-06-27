import argparse
import os
import shutil

import torch

from test_3D_util import test_all_case
from networks.net_factory_3d import net_factory_3d
parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str,
                    default='../data/2018LA_Seg_Training Set', help='Name of Experiment')
parser.add_argument('--exp', type=str,
                    default='NIH_Mean_Teacher_12_labeled', help='experiment_name')
parser.add_argument('--model', type=str,
                    default='unet_3D', help='model_name')
parser.add_argument('--checkpoint', type=str, default=None,
                    help='path to checkpoint; defaults to <snapshot>/<model>_best_model.pth')
parser.add_argument('--test_save_path', type=str, default=None,
                    help='directory for prediction files')
parser.add_argument('--num_classes', type=int, default=2,
                    help='output channel of network')


def Inference(FLAGS):
    snapshot_path = "../model/{}/{}".format(FLAGS.exp, FLAGS.model)
    num_classes = FLAGS.num_classes
    test_save_path = FLAGS.test_save_path or "../model/{}/Prediction".format(FLAGS.exp)

    if os.path.exists(test_save_path):
        shutil.rmtree(test_save_path)
    os.makedirs(test_save_path)
    net = net_factory_3d(net_type=FLAGS.model, in_chns=1, class_num=num_classes).cuda()
    save_mode_path = FLAGS.checkpoint or os.path.join(
        snapshot_path, '{}_best_model.pth'.format(FLAGS.model))
    weights = torch.load(save_mode_path, map_location="cpu")
    if isinstance(weights, dict) and "net" in weights:
        weights = weights["net"]
    weights = {k.replace("module.", "") if "module" in k else k: v for k, v in weights.items()}
    net.load_state_dict(weights)
    print("init weight from {}".format(save_mode_path))
    net.eval()
    avg_metric = test_all_case(net, base_dir=FLAGS.root_path, method=FLAGS.model, test_list="test.list", num_classes=num_classes,
                               patch_size=(112, 112, 80), stride_xy=18, stride_z=4, test_save_path=test_save_path)
    return avg_metric


if __name__ == '__main__':
    FLAGS = parser.parse_args()
    metric = Inference(FLAGS)
    print(metric)
