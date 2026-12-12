import os
import random
import yaml
import warnings
import logging
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR, StepLR
from torchmetrics import Accuracy
from tensorboardX import SummaryWriter

try:
    import thop
except ImportError:
    thop = None

try:
    import pynvml
except ImportError:
    pynvml = None

from models.loss import edl_digamma_loss
from models.dgg import build_model, MLP
from models.efficentgcn.lr_schedulers import create
from datasets import prepare_data, tabular_transformer
from utils import utils as U
from utils import my_collate, collect_ntu, adjust_lr


class initializer():
    def __init__(self, args=None):
        self.uncertainty = args.get('uncertainty', False)
        self.extract_mod = args.get('extract_mod', False)
        self.decision_mode = args.get('decision_mode', False)
        self.uncertainty_thresh = args.get('uncertainty_thresh', 0.8)
        self.num_classes = 2
        self.annealing_step = 10
        self.pose_name = args.get('pose_model', {}).get('model_name', '')
        self.pose_view = args.get('pose_view', 'j')
        self.args = args
        self.resume = args.get('resume', False)
        self.max_epoch = args.get('max_epoch', 300)
        self.last_param = {}
        self.dp = args.get('dp', False)
        self.init_save_dir()
        self.gate_type = args.get('gate_type', 'single')
        self.adjust_mod = args.get('adjust_mod', 'auto')

        logging.info('')
        logging.info('Starting preparing ...')
        self.init_environment()
        if self.decision_mode:
            logging.info('Decision-level fusion mode enabled; skipping backbone/dataloader initialization.')
            logging.info('Successful!')
            logging.info('')
            return

        self.init_dataloader()
        self.init_device()
        self.init_model()
        self.init_optimizer()
        self.init_lr_scheduler()
        self.init_loss_func()

        # Metrics
        self.train_acc = Accuracy(task="binary", num_classes=2).to(self.device)
        self.val_acc = Accuracy(task="binary", num_classes=2).to(self.device)
        self.test_acc = Accuracy(task="binary", num_classes=2).to(self.device)
        logging.info('Successful!')
        logging.info('')

    def _raw_model(self):
        return self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
    
    def init_dataloader(self):
        if 'pose_3d' in self.args['multiput'] and self.args['model_type'] == 'hi-trs':
            collate = my_collate
            self.data_shape = [3,7,1,17,3]
            self.input_shape = {'joint_seq': torch.rand([1,1]+self.data_shape).double(),'w_pad_mask':torch.zeros((3)).double()}
        elif 'pose_3d' in self.args['multiput'] and self.args['model_type'] == 'sktrans':
            collate = collect_ntu
            self.data_shape = [9,15,17,1]
            self.input_shape = torch.rand([1,1]+self.data_shape).double()
        elif self.args['model_type'] == 'efficentgcn':
            collate = None
            self.data_shape = [3, 6, 15, 18, 1]
            self.input_shape = torch.rand([1,1]+self.data_shape).double()
        elif self.args['model_type'] == 'motionbert':
            collate = None
            self.data_shape = [1, 15, 17, 3]
            self.input_shape = torch.rand([1,1]+self.data_shape)
        elif self.args['model_type'] == 'two_branch':
            collate = None
            self.input_shape = [(torch.rand([1,15,7]),torch.rand([1,1, 15, 17, 3])),0.5,0.5]
        else:
            collate = None
            self.data_shape = [15,7]
            self.input_shape = torch.rand([1,self.args['bs']]+self.data_shape)
        prep = prepare_data(self.args,dataset=self.args['dataset'],balance=self.args['balance'])
        train_data, val_data, test_data = prep.train_data, prep.val_data, prep.test_data
        shuffle = False if self.extract_mod else True
        logging.info("Data shuffle is:{}".format(shuffle))
        train_dataset = tabular_transformer(self.args,train_data,data_type=self.args['dataset'],random_move=True,scale_range=self.args['scale_range_train'])
        val_dataset = tabular_transformer(self.args,val_data,data_type=self.args['dataset'],random_move=False,scale_range=self.args['scale_range_test'])
        test_dataset = tabular_transformer(self.args,test_data,data_type=self.args['dataset'],random_move=False,scale_range=self.args['scale_range_test'])
        self.train_dataloader = DataLoader(train_dataset, batch_size=self.args['bs'], shuffle=shuffle,collate_fn=collate)
        self.val_dataloader = DataLoader(val_dataset, batch_size=self.args['bs'], shuffle=False,collate_fn=collate)
        self.test_dataloader = DataLoader(test_dataset, batch_size=self.args['bs'], shuffle=False,collate_fn=collate)
        
        if self.args['loss'] == 'bce':
            bc = train_dataset.bc
            class_weight = len(train_dataset) / (bc * 2)
            logging.info("BCE loss weight:{}".format(class_weight))
            self.class_weight = torch.tensor(class_weight)
        
    def init_save_dir(self):
        self.save_dir = U.set_logging(self.args)
        with open('{}/config.yaml'.format(self.save_dir), 'w') as f:
            yaml.dump(self.args, f)
        logging.info('Saving folder path: {}'.format(self.save_dir))
        
    def init_environment(self):
        np.random.seed(self.args['seed'])
        torch.manual_seed(self.args['seed'])
        random.seed(self.args['seed'])
        # torch.cuda.manual_seed(self.args['seed'])
        # torch.backends.cudnn.benchmark = True
        # torch.backends.cudnn.enabled = True

        self.global_step = 0
        self.model_name = '{}_{}_{}'.format(self.args['config'], self.args['model_type'], self.args['dataset'])
        self.scalar_writer = SummaryWriter(logdir=self.save_dir)
        warnings.filterwarnings('ignore')
        logging.info('Saving model name: {}'.format(self.model_name))
        
    def init_device(self):
        gpus = self.args.get('gpus', [])
        if isinstance(gpus, int):
            gpus = [gpus]
        self.args['gpus'] = gpus

        if len(gpus) > 0 and torch.cuda.is_available():
            available_gpus = torch.cuda.device_count()
            valid_gpus = [i for i in gpus if 0 <= i < available_gpus]
            if not valid_gpus:
                logging.warning(
                    'Requested GPUs %s are unavailable (device_count=%d); falling back to GPU 0.',
                    gpus, available_gpus
                )
                valid_gpus = [0]
            self.args['gpus'] = valid_gpus

            if pynvml is not None:
                try:
                    pynvml.nvmlInit()
                    for i in valid_gpus:
                        handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                        meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
                        memused = meminfo.used / 1024 / 1024
                        logging.info('GPU-%d used: %.1fMB', i, memused)
                    pynvml.nvmlShutdown()
                except Exception as e:
                    logging.warning('Skipping pynvml GPU memory check: %s', e)

            self.output_device = valid_gpus[0]
            self.device = torch.device('cuda:{}'.format(self.output_device))
            torch.cuda.set_device(self.output_device)
            if len(valid_gpus) <= 1:
                self.dp = False
        else:
            logging.info('Using CPU!')
            self.dp = False
            self.output_device = None
            self.device = torch.device('cpu')
            
    def init_model(self):
        self.model = build_model(self.args['model_type'], self.args)
        logging.info('Model: %s', self.args['model_type'])
        with open('{}/model.txt'.format(self.save_dir), 'w') as f:
            print(self.model, file=f)
        if thop is not None:
            try:
                flops, params = thop.profile(deepcopy(self.model), inputs=self.input_shape, verbose=False)
                logging.info('Model profile: {:.2f}M FLOPs and {:.2f}K Parameters'.format(flops / 1e6, params / 1e3))
            except Exception as e:
                logging.warning('Skipping FLOPs/Params profiling: %s', e)
        if self.dp:
            self.model = torch.nn.DataParallel(
                self.model.to(self.device), device_ids=self.args['gpus'], output_device=self.output_device
            )
        else:
            self.model = self.model.to(self.device)

        pretrained_cfg = self.args.get('pretrained_path', '')
        pretrained_model = ''
        if pretrained_cfg:
            if os.path.isfile(pretrained_cfg):
                pretrained_model = pretrained_cfg
            else:
                pretrained_model = '{}/{}.pth.tar'.format(pretrained_cfg, self.model_name)

        if pretrained_model and os.path.exists(pretrained_model):
            checkpoint = torch.load(pretrained_model, map_location=torch.device('cpu'))
            state = checkpoint['model'] if 'model' in checkpoint else checkpoint
            state = {k[7:] if k.startswith('module.') else k: v for k, v in state.items()}
            self._raw_model().load_state_dict(state)
            if isinstance(checkpoint, dict) and 'best_state' in checkpoint and 'cm' in checkpoint['best_state']:
                self.cm = checkpoint['best_state']['cm']
            logging.info('Pretrained model: {}'.format(pretrained_model))
        elif pretrained_cfg:
            logging.warning('Warning: Do NOT exist this pretrained model: {}!'.format(pretrained_model))
            logging.info('Create model randomly.')
        
        if self.gate_type == 'weight':
            logging.info("Build weight module")
            self.weight = torch.zeros(1, device=self.device)
            self.decision = MLP(n_inputs=34, n_outputs=1, mlp_width=64, mlp_depth=3, mlp_dropout=0.1, act=nn.Tanh()).to(self.device)
            self.weight.requires_grad = True
            
    def init_optimizer(self):
        try:
            optimizer = U.import_class('torch.optim.{}'.format(self.args['optimizer']))
        except Exception:
            logging.warning('Warning: Do NOT exist this optimizer: {}!'.format(self.args['optimizer']))
            logging.info('Try to use SGD optimizer.')
            self.args['optimizer'] = 'SGD'
            optimizer = U.import_class('torch.optim.SGD')

        raw_model = self._raw_model()

        if self.gate_type == 'single':
            if self.args['model_type'] == 'motionbert':
                self.optimizer = optimizer(
                    [
                        {"params": filter(lambda p: p.requires_grad, raw_model.backbone.parameters()), "lr": self.args['pose_model']['lr_backbone']},
                        {"params": filter(lambda p: p.requires_grad, raw_model.head.parameters()), "lr": self.args['pose_model']['lr_head']},
                    ],
                    lr=self.args['pose_model']['lr_backbone'],
                )
                optimizer_args = {
                    'lr_backbone': self.args['pose_model']['lr_backbone'],
                    'lr_head': self.args['pose_model']['lr_head'],
                    'weight_decay': self.args['pose_model']['weight_decay']
                }
            else:
                self.optimizer = optimizer(
                    self.model.parameters(),
                    lr=self.args['context_model']['lr'],
                    weight_decay=self.args['context_model']['weight_decay']
                )
                optimizer_args = {
                    'lr': self.args['context_model']['lr'],
                    'weight_decay': self.args['context_model']['weight_decay']
                }
            logging.info('Optimizer:{} {} {}'.format(self.optimizer, self.args['optimizer'], optimizer_args))
        elif self.gate_type == 'weight':
            contex_param_group = []
            pose_param_group = []
            for param in raw_model.context_model.parameters():
                if param.requires_grad:
                    contex_param_group += [{'params': param, 'lr': self.args['context_model']['lr'], 'weight_decay': self.args['context_model']['weight_decay']}]

            pose_param_group += [
                {"params": filter(lambda p: p.requires_grad, raw_model.pose_model.backbone.parameters()), "lr": self.args['pose_model']['lr_backbone']},
                {"params": filter(lambda p: p.requires_grad, raw_model.pose_model.head.parameters()), "lr": self.args['pose_model']['lr_head']},
            ]

            self.optimizer = optimizer(pose_param_group + contex_param_group, lr=self.args['pose_model']['lr_backbone'], weight_decay=self.args['pose_model']['weight_decay'])
            self.opt_w = optim.Adam([self.weight], lr=self.args['weight_lr'])
            self.opt_bias = optim.Adam(self.decision.parameters(), lr=self.args['bias_lr'])
        elif self.gate_type == 'weight_one':
            weight_module_group = [
                {"params": filter(lambda p: p.requires_grad, raw_model.gate_module.parameters()), "lr": self.args['fusion']['lr']}
            ]
            self.optimizer = optimizer(weight_module_group, lr=self.args['fusion']['lr'])
            optimizer_args = {
                'context_lr': self.args['context_model']['lr'],
                'pose_lr_backbone': self.args['pose_model']['lr_backbone'],
                'pose_lr_head': self.args['pose_model']['lr_head'],
                'fusion_lr': self.args['fusion']['lr'],
                'weight_decay': self.args['pose_model']['weight_decay']
            }
            logging.info('Optimizer:{} {} {}'.format(self.optimizer, self.args['optimizer'], optimizer_args))
        elif self.gate_type == 'attention':
            groups = []
            if self.args.get('finetune', False):
                for param in raw_model.context_model.parameters():
                    if param.requires_grad:
                        groups += [{'params': param, 'lr': self.args['context_model']['lr'], 'weight_decay': self.args['context_model']['weight_decay']}]

                groups += [
                    {"params": filter(lambda p: p.requires_grad, raw_model.pose_model.backbone.parameters()), "lr": self.args['pose_model']['lr_backbone']},
                    {"params": filter(lambda p: p.requires_grad, raw_model.pose_model.head.parameters()), "lr": self.args['pose_model']['lr_head']},
                ]

            groups += [
                {"params": filter(lambda p: p.requires_grad, raw_model.gate_module.parameters()), "lr": self.args['fusion']['lr']}
            ]
            self.optimizer = optimizer(groups, lr=self.args['fusion']['lr'])
            optimizer_args = {
                'context_lr': self.args['context_model']['lr'],
                'pose_lr_backbone': self.args['pose_model']['lr_backbone'],
                'pose_lr_head': self.args['pose_model']['lr_head'],
                'fusion_lr': self.args['fusion']['lr'],
                'weight_decay': self.args['pose_model']['weight_decay']
            }
            logging.info('Optimizer:{} {} {}'.format(self.optimizer, self.args['optimizer'], optimizer_args))
        elif self.gate_type == 'transformer':
            weight_module_group = [
                {"params": filter(lambda p: p.requires_grad, raw_model.gate_module.parameters()), "lr": self.args['fusion']['lr']}
            ]
            self.optimizer = optimizer(weight_module_group, lr=self.args['fusion']['lr'])
            logging.info('Optimizer:{} {}'.format(self.optimizer, self.args['optimizer']))
        else:
            self.optimizer = optimizer(self.model.parameters(), lr=self.args['fusion']['lr'])
            logging.info('Optimizer:{} {}'.format(self.optimizer, self.args['optimizer']))
            

    def init_lr_scheduler(self):
        if self.args['model_type'] == 'trep':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=64)
            logging.info('LR_Scheduler: {} T_max:{}'.format(self.scheduler, 64))
        elif self.args['model_type'] == 'motionbert':
            step_size = 1
            self.scheduler = StepLR(self.optimizer,step_size=step_size,gamma=self.args['lr_decay'])
            logging.info('LR_Scheduler: {} gamma:{} stepsize:{}'.format(self.scheduler, self.args['lr_decay'],step_size))
        else:
            scheduler_args = self.args['scheduler_args'][self.args['lr_scheduler']]
            max_epoch = scheduler_args['max_epoch']
            self.scheduler = StepLR(self.optimizer,step_size=1,gamma=self.args['lr_decay'])
            # logging.info('LR_Scheduler: {} gamma:{}'.format(StepLR, self.args['lr_decay']))
            # self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=32)
            logging.info('LR_Scheduler: {} T_max:{}'.format(self.scheduler, 1))
        

    def init_loss_func(self):
        if self.uncertainty:
            self.uncertainty_loss = edl_digamma_loss
        if self.args['loss'] == 'ce':
            self.loss = nn.CrossEntropyLoss().to(self.device)
        elif self.args['loss'] == 'bce':
            #weight=self.class_weight.to(self.device)
            self.loss = nn.BCEWithLogitsLoss().to(self.device)
        logging.info('Loss function: {}'.format(self.loss.__class__.__name__))
        
    def check_model_params(self):
        train_name = []
        no_updata = []
        model_param = deepcopy(self.model.state_dict())
        # for name,param in self.model.named_parameters():
        #     print("name:{} ,params:{}".format(name,param))
        if len(self.last_param) == 0:
            for k,v in model_param.items():
                self.last_param[k] = v
            # self.last_param = self.model.named_parameters()
        else:
            for name,param in model_param.items():
                train_name.append(name)
                last_parm = self.last_param[name]
                param_diff = param - last_parm
                # print("param diff:",param_diff)
                # print("last param:{}, current param:{}".format(last_parm,param))
                if torch.sum(param_diff) == 0:
                    no_updata.append(name)
                    print("name:{} is not update!!!!!!!!!!!!!!!!!!!".format(name))
                self.last_param[name] = param
        print(no_updata)