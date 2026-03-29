import time
import torch
import argparse

parser = argparse.ArgumentParser()


parser.add_argument('--epoch_pre', type=int, default=10)

parser.add_argument('--epoch_stu', type=int, default=100)

parser.add_argument('--dropout', type=float, default=0.2)

parser.add_argument('--lr', type=float, default=0.001)
parser.add_argument('--weight_decay', type=float, default=5e-4)

parser.add_argument('--K', type=str, default=1, help='k')
parser.add_argument('--length', type=str, default=6, help='length')
parser.add_argument('--dataset', type=str, default="CardiovascularInfections", help='dataset.')

parser.add_argument('--no_cuda', action='store_false', default=True, help='Disables CUDA training.')
parser.add_argument('--seed', type=int, default=25, help='Random seed.')
args = parser.parse_args()
args.device = torch.device('cuda:0' if args.no_cuda and torch.cuda.is_available() else 'cpu')

