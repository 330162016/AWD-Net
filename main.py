import time
import warnings

import torch
import torch.backends.cudnn as cudnn
import torch.optim
from torch import nn
import inspect
from models.AWDNET import AWD
from models.SSRNET import SSRNET
from models.SingleCNN import SpatCNN, SpecCNN
from models.TFNet import TFNet, ResTFNet
from models.SSFCNN import SSFCNN, ConSSFCNN
from models.MSDCNN import MSDCNN
from models.MCT import MCT
from utils import *
from data_loader import build_datasets
from validate import validate
from train import train
import pdb
import args_parser
from torch.nn import functional as F
args = args_parser.args_parser()
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# print (args)
# python main.py -arch AWD -dataset PaviaU --mid_ckpt ./checkpoints/PaviaU_GMCT2.pkl --freeze_mid
# 忽略CUDA算力不匹配的警告
warnings.filterwarnings("ignore", category=UserWarning, module='torch.cuda')

def main():
    # Custom dataloader
    train_list, test_list = build_datasets(args.root,
                                           args.dataset,
                                           args.image_size,
                                           args.n_select_bands,
                                           args.scale_ratio)
    if args.dataset == 'PaviaU':
      args.n_bands = 103
    elif args.dataset == 'Pavia':
      args.n_bands = 102
    elif args.dataset == 'Botswana':
      args.n_bands = 145
    elif args.dataset == 'KSC':
      args.n_bands = 176
    elif args.dataset == 'Urban':
      args.n_bands = 162
    elif args.dataset == 'IndianP':
      args.n_bands = 200
    elif args.dataset == 'Washington':
      args.n_bands = 191
    elif args.dataset == 'MUUFL_HSI':
      args.n_bands = 64
    elif args.dataset == 'salinas_corrected':
      args.n_bands = 204
    elif args.dataset == 'Houston_HSI':
      args.n_bands = 144
    # Build the models
    if args.arch == 'SSFCNN':
      model = SSFCNN(args.scale_ratio,
                     args.n_select_bands,
                     args.n_bands).cuda()
    elif args.arch == 'ConSSFCNN':
      model = ConSSFCNN(args.scale_ratio,
                        args.n_select_bands,
                        args.n_bands).cuda()
    elif args.arch == 'TFNet':
      model = TFNet(args.scale_ratio,
                    args.n_select_bands,
                    args.n_bands).cuda()
    elif args.arch == 'ResTFNet':
      model = ResTFNet(args.scale_ratio,
                       args.n_select_bands,
                       args.n_bands).cuda()
    elif args.arch == 'MSDCNN':
      model = MSDCNN(args.scale_ratio,
                     args.n_select_bands,
                     args.n_bands).cuda()
    elif args.arch == 'SSRNET' or args.arch == 'SpatRNET' or args.arch == 'SpecRNET':
      model = SSRNET(args.arch,
                     args.scale_ratio,
                     args.n_select_bands,
                     args.n_bands,
                     ).cuda()
    elif args.arch == 'SpatCNN':
      model = SpatCNN(args.scale_ratio,
                     args.n_select_bands,
                     args.n_bands).cuda()
    elif args.arch == 'SpecCNN':
      model = SpecCNN(args.scale_ratio,
                     args.n_select_bands,
                     args.n_bands).cuda()
    elif args.arch == 'MCT' :
      model = MCT(args.arch,
                     args.scale_ratio,
                     args.n_select_bands,
                     args.n_bands,
                     ).cuda()
    elif args.arch == 'AWD' :
      model = AWD(args.scale_ratio,
                  args.n_select_bands,
                  args.n_bands, width=48, num_blks=8,
                  drop_path_rate=0., drop_out_rate=0.1, fusion_from=-1, fusion_to=1000, dual=True).cuda()
      print(args)
    elif args.arch == 'GMCT_hsi' :
      model = GMCT_hsi(args.scale_ratio,
                     args.n_select_bands,
                     args.n_bands,width=48, num_blks=8,
                 drop_path_rate=0., drop_out_rate=0.1, fusion_from=-1, fusion_to=1000, dual=True).cuda()

    elif args.arch == 'GMCT_msi' :
      model = GMCT_msi(args.scale_ratio,
                     args.n_select_bands,
                     args.n_bands,width=48, num_blks=8,
                 drop_path_rate=0., drop_out_rate=0.1, fusion_from=-1, fusion_to=1000, dual=True).cuda()

    elif args.arch == 'GMCT2':
      # 先构造“单轮” GMCT2 的工厂（便于权重共享）
      core_ctor = lambda: GMCT2(
          args.scale_ratio,
          args.n_select_bands,
          args.n_bands,
          width=48, num_blks=8,
          drop_path_rate=0., drop_out_rate=0.1, fusion_from=-1, fusion_to=1000, dual=True
      )

      if getattr(args, 'T', 1) is not None and args.T > 1:
          # 用迭代封装器包一层；T>1 才启用
          model = IterativeGMCT(
              core_ctor=core_ctor,
              T=args.T,
              share_weights=not getattr(args, 'no_share', False),
              n_bands=args.n_bands,
              scale_ratio=int(args.scale_ratio),
              sensor_kernel=getattr(args, 'sensor_kernel', 5),
              sensor_sigma=getattr(args, 'sensor_sigma', 1.0),
              return_stages=False,  # 需要多阶段监督时再 True
          ).cuda()
      else:
          # 退化到原始 GMCT2（T=1）
          model = core_ctor().cuda()

    elif args.arch == 'GMCT2_lr':
      # 先构造“单轮” GMCT2 的工厂（便于权重共享）
      core_ctor = lambda: GMCT2_lr(
          args.scale_ratio,
          args.n_select_bands,
          args.n_bands,
          width=48, num_blks=8,
          drop_path_rate=0., drop_out_rate=0.1, fusion_from=-1, fusion_to=1000, dual=True
      )

      if getattr(args, 'T', 1) is not None and args.T > 1:
          # 用迭代封装器包一层；T>1 才启用
          model = IterativeGMCT(
              core_ctor=core_ctor,
              T=args.T,
              share_weights=not getattr(args, 'no_share', False),
              n_bands=args.n_bands,
              scale_ratio=int(args.scale_ratio),
              sensor_kernel=getattr(args, 'sensor_kernel', 5),
              sensor_sigma=getattr(args, 'sensor_sigma', 1.0),
              return_stages=False,  # 需要多阶段监督时再 True
          ).cuda()
      else:
          # 退化到原始 GMCT2（T=1）
          model = core_ctor().cuda()

    elif args.arch == 'CYH_GCSE_lr' :
      model = CYH_GCSE_lr(args.scale_ratio,
                     args.n_select_bands,
                     args.n_bands,width=48, num_blks=8,
                 drop_path_rate=0., drop_out_rate=0.1, fusion_from=-1, fusion_to=1000, dual=True).cuda()
    elif args.arch == 'CYH_GCSE_msi' :
      model = CYH_GCSE_msi(args.scale_ratio,
                     args.n_select_bands,
                     args.n_bands,width=48, num_blks=8,
                 drop_path_rate=0., drop_out_rate=0.1, fusion_from=-1, fusion_to=1000, dual=True).cuda()
    # 原始的初始化实例

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # # 🔽 新增：若指定就加载 PaviaU_GMCT2.pkl 的中间融合权重并冻结，只保留右上注意力 + 融合头
    # if getattr(args, 'freeze_mid', False):
    #     model.load_mid_fusion_and_freeze(args.mid_ckpt)
    #
    # # 🔽 只用可训练参数（requires_grad=True）构建优化器
    # optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    #
    print("[debug] class name:", model.__class__.__name__)
    print("[debug] defined in file:", inspect.getfile(model.__class__))
    parameter_nums = sum(p.numel() for p in model.parameters())
    print("Model size:", str(float(parameter_nums / 1e6)) + 'M')

    # # Load the trained model parameters
    model_path = args.model_path.replace('dataset', args.dataset) \
                                .replace('arch', args.arch)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path), strict=False)
        print ('Load the chekpoint of {}'.format(model_path))
        recent_psnr = validate(test_list,
                                args.arch,
                                model,
                                0,
                                args.n_epochs)
        print ('psnr: ', recent_psnr)

    # Loss and Optimizer
    criterion = nn.MSELoss().cuda()


    best_psnr = 0
    best_psnr = validate(test_list,
                          args.arch,
                          model,
                          0,
                          args.n_epochs)
    print ('psnr: ', best_psnr)

    # Epochs
    print ('Start Training: ')
    best_epoch = 0
    for epoch in range(args.n_epochs):
        # One epoch's training inception v3
        print ('Train_Epoch_{}: '.format(epoch))
        train(train_list,
              args.image_size,
              args.scale_ratio,
              args.n_bands,
              args.arch,
              model,
              optimizer,
              criterion,
              epoch,
              args.n_epochs)

        # One epoch's validation
        print ('Val_Epoch_{}: '.format(epoch))
        recent_psnr = validate(test_list,
                                args.arch,
                                model,
                                epoch,
                                args.n_epochs)
        print ('psnr: ', recent_psnr)

        # # save model
        is_best = recent_psnr > best_psnr
        best_psnr = max(recent_psnr, best_psnr)
        # if epoch > 9000 and epoch % 50 == 0:
        #     model_path_ = model_path.split('.pkl')[0] + 'ep' + str(epoch) + '.pkl'
        #     print(model_path_)
        #     torch.save(model.state_dict(), model_path_)
        if is_best:
          best_epoch=epoch
          if best_psnr > 0:
            torch.save(model.state_dict(), model_path)
            print ('Saved!')
            print ('')
        print('best psnr:', best_psnr, 'at epoch:', best_epoch)

    print ('best_psnr: ', best_psnr)

if __name__ == '__main__':
    main()
