
import torch
import torch.nn.functional as F
import numpy as np
from torchmetrics import Accuracy, F1Score, AUROC,Precision,Recall,ConfusionMatrix
import os, sys, shutil, logging, json, torch,copy
from time import time, strftime, localtime
from sklearn import metrics

def load_pretrained_weights(model, checkpoint):
    """Load pretrianed weights to model
    Incompatible layers (unmatched in name or size) will be ignored
    Args:
    - model (nn.Module): network model, which must not be nn.DataParallel
    - weight_path (str): path to pretrained weights
    """
    import collections
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    model_dict = model.state_dict()
    new_state_dict = collections.OrderedDict()
    matched_layers, discarded_layers = [], []
    for k, v in state_dict.items():
        # If the pretrained state_dict was saved as nn.DataParallel,
        # keys would contain "module.", which should be ignored.
        if k.startswith('module.'):
            k = k[7:]
        if k in model_dict and model_dict[k].size() == v.size():
            new_state_dict[k] = v
            matched_layers.append(k)
        else:
            discarded_layers.append(k)
    model_dict.update(new_state_dict)
    model.load_state_dict(model_dict, strict=True)
    print('load_weight', len(matched_layers))
    return model

def import_class(name):
    components = name.split('.')
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod

def resample(ori_len, target_len, replay=False, randomness=True):
    if replay:
        if ori_len > target_len:
            st = np.random.randint(ori_len-target_len)
            return range(st, st+target_len)  # Random clipping from sequence
        else:
            return np.array(range(target_len)) % ori_len  # Replay padding
    else:
        if randomness:
            even = np.linspace(0, ori_len, num=target_len, endpoint=False)
            if ori_len < target_len:
                low = np.floor(even)
                high = np.ceil(even)
                sel = np.random.randint(2, size=even.shape)
                result = np.sort(sel*low+(1-sel)*high)
            else:
                interval = even[1] - even[0]
                result = np.random.random(even.shape)*interval + even
            result = np.clip(result, a_min=0, a_max=ori_len-1).astype(np.uint32)
        else:
            result = np.linspace(0, ori_len, num=target_len, endpoint=False, dtype=int)
        return result
    
def crop_scale(motion, scale_range=[1, 1]):
    '''
        Motion: [(M), T, 17, 3].
        Normalize to [-1, 1]
    '''
    result = copy.deepcopy(motion)
    valid_coords = motion[motion[..., 2]!=0][:,:2]
    if len(valid_coords) < 4:
        return np.zeros(motion.shape)
    xmin = min(valid_coords[:,0])
    xmax = max(valid_coords[:,0])
    ymin = min(valid_coords[:,1])
    ymax = max(valid_coords[:,1])
    ratio = np.random.uniform(low=scale_range[0], high=scale_range[1], size=1)[0]
    scale = max(xmax-xmin, ymax-ymin) * ratio
    if scale==0:
        return np.zeros(motion.shape)
    xs = (xmin+xmax-scale) / 2
    ys = (ymin+ymax-scale) / 2
    result[...,:2] = (motion[..., :2]- [xs,ys]) / scale
    result[...,:2] = (result[..., :2] - 0.5) * 2
    result = np.clip(result, -1, 1)
    return result

class adjust_lr():
    def __init__(self,optimizer,args, decision=False):
        self.optimizer = optimizer
        self.args = args
        self.decision = decision
        self.lr = 0
        self.epoch = 0
    def __call__(self,epoch):
        
        self.epoch = epoch
        # lr = args.learning_rate * (0.2 ** (epoch // 2))
        if self.decision:
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = param_group['lr'] / 3
            logging.info('Updating learning rate to {}'.format(param_group['lr']))
            return
        if self.args['lradj']=='type1':
            lr_adjust = {epoch: self.args['lr'] * (0.5 ** ((epoch-1) // 1))}
        elif self.args['lradj']=='type2':
            lr_adjust = {
                2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6, 
                10: 5e-7, 15: 1e-7, 20: 5e-8
            }
        if epoch in lr_adjust.keys():
            self.lr = lr_adjust[epoch]
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.lr
            logging.info('Updating learning rate to {}'.format(self.lr))
            
    def state_dict(self):
        return {'lr': self.lr,'epoch':self.epoch}
    
    def load_state_dict(self,params):
        self.lr = params['lr']
        self.epoch = params['epoch']

class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=1e-3):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta

    def __call__(self, val_metric, model,best_state, optimizer,scheduler,epoch, work_dir,save_dir,model_name,weight=None,bias=None,mod='max'):
        for key in model.keys():
            model[key] = model[key].cpu()
            checkpoint = {
                'model':model, 'optimizer':optimizer, 'scheduler':scheduler,
                'best_state':best_state, 'epoch':epoch,
            }
        
        if weight is not None:
            checkpoint['weight'] = weight.cpu()
        if bias is not None:
            save_bias = True
            for key in bias.keys():
                bias[key] = bias[key].cpu()
            checkpoint['bias'] = bias
        cp_name = '{}/checkpoint.pth.tar'.format(work_dir)
        torch.save(checkpoint, cp_name)
        if mod == 'min':
            score = -val_metric
        elif mod == 'max':
            score = val_metric
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_metric, best_state, cp_name,save_dir,model_name)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience and self.patience > 0:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_metric, best_state, cp_name,save_dir,model_name)
            self.counter = 0

    def save_checkpoint(self, val_loss, best_state, path,save_dir,model_name):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        shutil.copy(path, '{}/{}.pth.tar'.format(save_dir, model_name))
        with open('{}/reco_results.json'.format(save_dir), 'w') as f:
            del best_state['cm']
            json.dump(best_state, f)
        self.val_loss_min = val_loss
        
def get_current_timestamp():
    ct = time()
    ms = int((ct - int(ct)) * 1000)
    return '[ {},{:0>3d} ] '.format(strftime('%Y-%m-%d %H:%M:%S', localtime(ct)), ms)

def create_folder(folder):
    if not os.path.exists(folder):
        os.makedirs(folder)
        
def set_logging(args):
    ct = strftime('%Y-%m-%d %H-%M-%S')
    save_dir = '{}/{}_{}_{}/{}'.format(args['work_dir'], args['config'], args['model_type'], args['dataset'], ct)
    create_folder(save_dir)
    log_format = '[ %(asctime)s ] %(message)s'
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format=log_format)
    handler = logging.FileHandler('{}/log.txt'.format(save_dir), mode='w', encoding='UTF-8')
    handler.setFormatter(logging.Formatter(log_format))
    logging.getLogger().addHandler(handler)
    return save_dir

def load_checkpoint(work_dir, model_name='resume'):
    if model_name == 'resume':
        file_name = '{}/checkpoint.pth.tar'.format(work_dir)
    else:
        dirs, accs = {}, {}
        work_dir = '{}/{}'.format(work_dir, model_name)
        if os.path.exists(work_dir):
            for i, dir_time in enumerate(os.listdir(work_dir)):
                if os.path.isdir('{}/{}'.format(work_dir, dir_time)):
                    state_file = '{}/{}/reco_results.json'.format(work_dir, dir_time)
                    if os.path.exists(state_file):
                        with open(state_file, 'r') as f:
                            best_state = json.load(f)
                        accs[str(i+1)] = best_state['acc']
                        dirs[str(i+1)] = dir_time
        if len(dirs) == 0:
            logging.warning('Warning: Do NOT exists any model in workdir!')
            logging.info('Evaluating initial or pretrained model.')
            return None
        logging.info('Please choose the evaluating model from the following models.')
        logging.info('Default is the initial or pretrained model.')
        for key in dirs.keys():
            logging.info('({}) accuracy: {:.2%} | training time: {}'.format(key, accs[key], dirs[key]))
        logging.info('Your choice (number of the model, q for quit): ')
        while True:
            idx = input(get_current_timestamp())
            if idx == '':
                logging.info('Evaluating initial or pretrained model.')
                return None
            elif idx in dirs.keys():
                break
            elif idx == 'q':
                logging.info('Quit!')
                sys.exit(1)
            else:
                logging.info('Wrong choice!')
        file_name = '{}/{}/{}.pth.tar'.format(work_dir, dirs[idx], model_name)
    try:
        checkpoint = torch.load(file_name, map_location=torch.device('cpu'))
    except:
        logging.info('')
        logging.error('Error: Wrong in loading this checkpoint: {}!'.format(file_name))
        raise ValueError()
    return checkpoint


def save_checkpoint(model, optimizer, scheduler, epoch, best_state, is_best, work_dir, save_dir, model_name):
    for key in model.keys():
        model[key] = model[key].cpu()
    checkpoint = {
        'model':model, 'optimizer':optimizer, 'scheduler':scheduler,
        'best_state':best_state, 'epoch':epoch,
    }
    cp_name = '{}/checkpoint.pth.tar'.format(work_dir)
    torch.save(checkpoint, cp_name)
    if is_best:
        shutil.copy(cp_name, '{}/{}.pth.tar'.format(save_dir, model_name))
        with open('{}/reco_results.json'.format(save_dir), 'w') as f:
            del best_state['cm']
            json.dump(best_state, f)
            
def autopad_mask(mask_list):

    #get max length
    max_len = 0
    for mask in mask_list:
        max_len = max(mask.shape[0], max_len)

    max_len = max_len #for information fusion token

    data_num = len(mask_list)

    result = np.ones((data_num, 1, max_len+1))

    result[:, 0, -1] = 0 #for information fusion token
    # result[:, 1, -1] = 0

    for i in range(data_num):
        mask = mask_list[i]
        this_len = mask.shape[0]
        result[i, 0, :this_len] = mask
        # result[i, 1, :this_len] = mask
    return result

def pad_joint_seq(seq_list):
    max_len = 0
    for seq in seq_list:
        max_len = max(seq.shape[0], max_len)

    _, w_size, body_num, j_num, j_dim = seq_list[0].shape
    assert body_num == 1 and (j_dim == 3 or j_dim == 9 or j_dim == 8 or j_dim == 4 or j_dim == 12 or j_dim == 2 or j_dim == 6)

    result = np.zeros(((len(seq_list), max_len, w_size, body_num, j_num, j_dim)))

    for seq_idx, seq in enumerate(seq_list):
        w_num = seq.shape[0]
        assert w_num <= max_len
        result[seq_idx, :w_num] = seq
    result = np.array(result)
    return result

def my_collate(batch):


    #joint seq list
    # print("batch:",batch.shape)
    joint_seq = []
    label = []
    w_pad_mask = []
    context = []
    two_branch = False
    for item ,y  in batch:
        if isinstance(item,tuple) and len(item) == 2:
            two_branch = True
            joint_seq.append(item[1]['joint_seq'])
            w_pad_mask.append(item[1]['w_pad_mask'])
            context.append(item[0])
        else:
            joint_seq.append(item['joint_seq'])
            w_pad_mask.append(item['w_pad_mask'])
    # joint_seq = [item['joint_seq'] for item in batch]
        label.append(y)
    joint_seq = pad_joint_seq(joint_seq)
    joint_seq = torch.tensor(joint_seq) #to pytorch tensor

    #label list
    # label = [item['label'] for item in batch]
    label = torch.tensor(np.array(label))


    # w_pad_mask = [item['w_pad_mask'] for item in batch]
    w_pad_mask = autopad_mask(w_pad_mask)
    w_pad_mask = torch.tensor(w_pad_mask)

    assert joint_seq.shape[1] == w_pad_mask.shape[2] - 1

    if two_branch:
        context = torch.tensor(context)
        return (context,{'joint_seq': joint_seq,'w_pad_mask':w_pad_mask}),label
    else:
        return {'joint_seq': joint_seq,'w_pad_mask':w_pad_mask},label

def _rot(rot):
    cos_r, sin_r = rot.cos(), rot.sin()
    zeros = rot.new(rot.size()[:2] + (1,)).zero_()
    ones = rot.new(rot.size()[:2] + (1,)).fill_(1)

    r1 = torch.stack((ones, zeros, zeros),dim=-1)
    rx2 = torch.stack((zeros, cos_r[:,:,0:1], sin_r[:,:,0:1]), dim = -1)
    rx3 = torch.stack((zeros, -sin_r[:,:,0:1], cos_r[:,:,0:1]), dim = -1)
    rx = torch.cat((r1, rx2, rx3), dim = 2)

    ry1 = torch.stack((cos_r[:,:,1:2], zeros, -sin_r[:,:,1:2]), dim =-1)
    r2 = torch.stack((zeros, ones, zeros),dim=-1)
    ry3 = torch.stack((sin_r[:,:,1:2], zeros, cos_r[:,:,1:2]), dim =-1)
    ry = torch.cat((ry1, r2, ry3), dim = 2)

    rz1 = torch.stack((cos_r[:,:,2:3], sin_r[:,:,2:3], zeros), dim =-1)
    r3 = torch.stack((zeros, zeros, ones),dim=-1)
    rz2 = torch.stack((-sin_r[:,:,2:3], cos_r[:,:,2:3],zeros), dim =-1)
    rz = torch.cat((rz1, rz2, r3), dim = 2)

    rot = rz.matmul(ry).matmul(rx)
    return rot
    
def _transform(x, theta,pose_dim=3):
    x = x.contiguous().view(x.size()[:2] + (-1, pose_dim))
    rot = x.new(x.size()[0],pose_dim).uniform_(-theta, theta)
    rot = rot.repeat(1, x.size()[1])
    rot = rot.contiguous().view((-1, x.size()[1], pose_dim))
    rot = _rot(rot)
    x = torch.transpose(x, 2, pose_dim)
    x = torch.matmul(rot, x)
    x = torch.transpose(x, 2, pose_dim)

    x = x.contiguous().view(x.size()[:2] + (-1,))
    return x
    
def collect_ntu(batch):
    #TODO: 可以尝试挑选非零样本
    
    theta = 0.3
    # x,y = batch
    new_x,new_y = [],[]
    for x,y in batch:
        new_x.append(x)
        new_y.append(y)
    
    x = torch.from_numpy(np.stack(new_x,0))
    y = torch.tensor(new_y)
    N,C,T,V,M= x.shape
    # print("x shape:",x.shape)
    x = x.permute(0,2,4,3,1).contiguous()
    x = _transform(x,theta)
    x = x.view(N,T,M*V,C)
    x = x.view(N,T,M,V,C)
    x = x.permute(0,4,1,3,2).contiguous()
    
    return x,y
    
    
def get_device():
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    return device


def one_hot_embedding(labels, num_classes=10):
    # Convert to One Hot Encoding
    y = torch.eye(num_classes)
    return y[labels]

def relu_evidence(y):
    return F.relu(y)


def exp_evidence(y):
    return torch.exp(torch.clamp(y, -10, 10))


def softplus_evidence(y):
    return F.softplus(y)

def flatten_list(result_all):
    result_flatten = []
    for result in result_all:
        result_flatten.extend(result)
    result_flatten = np.array(result_flatten) 
    return result_flatten

def calculate_uncertainty(model, test_loader,uncertainty_flage=False,device = 'cuda'):

    pred_all,prob_all,label_all,uncertainty_all = [],[],[],[]
    pred_tmp = []
    num_classes=2
    
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        for i, (inputs, labels) in enumerate(test_loader):

            if isinstance(inputs,dict):
                inputs = {
                    'joint_seq':inputs['joint_seq'].to(device),
                    'w_pad_mask':inputs['w_pad_mask'].to(device)
                }
            elif len(inputs) == 2:
                inputs = (inputs[0].to(device),
                          {
                            'joint_seq':inputs[1]['joint_seq'].to(device),
                            'w_pad_mask':inputs[1]['w_pad_mask'].to(device)
                          })
            else:
                inputs = inputs.to(device)
            labels = labels.to(device)
            # print("inputs:",inputs['joint_seq'][0])
            # print("inputs:",inputs['joint_seq'][1])
            output = model(inputs)
            # print("output:",output)
            # break
            # print("output:",output.shape)
            
            if uncertainty_flage:
                evidence = relu_evidence(output)
                alpha = evidence + 1
                uncertainty = num_classes / torch.sum(alpha, dim=1, keepdim=True)
                _, preds = torch.max(output, 1)
                prob = alpha / torch.sum(alpha, dim=1, keepdim=True)
                output = output.flatten()
                prob = prob[:,1]
                preds = preds.flatten()
                prob_all.append(prob.cpu().detach().numpy())
                uncertainty_all.append(uncertainty.cpu().detach().numpy())
            else:
                pred_tmp.append(output.cpu().numpy())
                _, preds = torch.max(output, 1)
                # print("preds shape:",preds.shape)
                prob_all.append(preds.cpu().numpy())
                uncertainty_all = []
            pred_all.append(preds.cpu().numpy()) 
            label_all.append(labels.cpu().numpy())  
    pred_all = flatten_list(pred_all)
    prob_all = flatten_list(prob_all)
    label_all = flatten_list(label_all)
    pred_tmp = flatten_list(pred_tmp)
    auc = metrics.roc_auc_score(label_all,pred_tmp)
    if len(uncertainty_all) > 0:uncertainty_all = flatten_list(uncertainty_all)
    return pred_all,prob_all,label_all,uncertainty_all,auc

def calculate_uncertainty_weight(model, test_loader,uncertainty_flage=False,device = 'cuda'):

    pred_all,prob_all,label_all,uncertainty_all = [],[],[],[]
    c_pred_all,p_pred_all,c_prob_all,p_prob_all,c_uncertainty_all,p_uncertainty_all = [],[],[],[],[],[]
    num_classes=2
    
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        for i, (inputs, labels) in enumerate(test_loader):

            if isinstance(inputs,dict):
                inputs = {
                    'joint_seq':inputs['joint_seq'].to(device),
                    'w_pad_mask':inputs['w_pad_mask'].to(device)
                }
            elif len(inputs) == 2:
                inputs = (inputs[0].to(device),inputs[1].to(device))
            else:
                inputs = inputs.to(device)
            labels = labels.to(device)
            output,prob,c_out,p_out = model(inputs)
            _, preds = torch.max(output, 1)
            evidence = relu_evidence(output)
            alpha = evidence + 1
            uncertainty = num_classes / torch.sum(alpha, dim=1, keepdim=True)
            # print("output:",output.shape)
            pred_all.append(preds.cpu().numpy())
            prob_all.append(prob.cpu().numpy()) 
            label_all.append(labels.cpu().numpy())
            uncertainty_all.append(uncertainty.cpu().detach().numpy())
            
            _,c_preds = torch.max(c_out,1)
            _,p_preds = torch.max(p_out,1)
            c_pred_all.append(c_preds.cpu().numpy())
            p_pred_all.append(p_preds.cpu().numpy())
            
            c_evidence = relu_evidence(c_out)
            c_alpha = c_evidence + 1
            c_prob = c_alpha / torch.sum(c_alpha, dim=1, keepdim=True)
            c_uncertainty = num_classes / torch.sum(c_alpha, dim=1, keepdim=True)
            c_prob_all.append(c_prob.cpu().numpy())
            c_uncertainty_all.append(c_uncertainty.cpu().numpy())
            
            p_evidence = relu_evidence(p_out)
            p_alpha = p_evidence + 1
            p_prob = p_alpha / torch.sum(p_alpha, dim=1, keepdim=True)
            p_uncertainty = num_classes / torch.sum(p_alpha, dim=1, keepdim=True)
            p_prob_all.append(p_prob.cpu().numpy())
            p_uncertainty_all.append(p_uncertainty.cpu().numpy())
            
    pred_all = flatten_list(pred_all)
    prob_all = flatten_list(prob_all)
    c_pred_all = flatten_list(c_pred_all)
    c_prob_all = flatten_list(c_prob_all)
    p_prob_all = flatten_list(p_prob_all)
    p_pred_all = flatten_list(p_pred_all)
    label_all = flatten_list(label_all)
    if len(uncertainty_all) > 0:uncertainty_all = flatten_list(uncertainty_all)
    if len(c_uncertainty_all) > 0:c_uncertainty_all = flatten_list(c_uncertainty_all)
    if len(p_uncertainty_all) > 0:p_uncertainty_all = flatten_list(p_uncertainty_all)
    return (pred_all,prob_all,uncertainty_all),(c_pred_all,c_prob_all,c_uncertainty_all),(p_pred_all,p_prob_all,p_uncertainty_all),label_all

def cal_metric(metric_type,uncertainty,uncertainty_thresh,pred_all,prob_all,uncertainty_all,label_all):
    if uncertainty:
        # pred_all,prob_all,label_all,uncertainty_all = calculate_uncertainty(lit_model,test_loader,uncertainty)
        result_prob = prob_all[np.where(uncertainty_all <= uncertainty_thresh)[0],...]
        result_pred = pred_all[np.where(uncertainty_all <= uncertainty_thresh)[0],...]
        target = label_all[np.where(uncertainty_all <= uncertainty_thresh)[0],...]
    result_prob,target,result_pred = torch.tensor(prob_all),torch.tensor(label_all),torch.tensor(pred_all)
        
    _,target_single = torch.max(target,1)
    _,result_prob_single = torch.max(result_prob,1)
    # _,result_pred_single = torch.max(result_pred,1)
    acc = Accuracy(task="binary", num_classes=2)
    precision = Precision(task='binary',num_classes=2)
    auroc = AUROC(task = "binary")
    recall = Recall(task='binary',num_classes=2)
    confmat = ConfusionMatrix(task="binary", num_classes=2)
    acc_score = round(float(acc(result_prob,target).numpy()),2)
    pred_acc = round(float(acc(result_pred,target_single).numpy()),2)
    auroc_score = auroc(result_prob,target)
    pred_auroc_score = auroc(result_pred,target)
    precision_score = round(float(precision(result_prob_single,target_single).numpy()),2)
    pred_precision_score = round(float(precision(result_pred,target_single).numpy()),2)
    recall_score = round(float(recall(result_prob_single,target_single).numpy()),2)
    pred_recall_score = round(float(recall(result_pred,target_single).numpy()),2)
    confmat_data = confmat(result_prob_single,target_single).numpy()
    pred_confmat_data = confmat(result_pred,target_single).numpy()
    f1 = round((2*precision_score*recall_score)/(precision_score + recall_score),2)
    pred_f1 = round((2*pred_precision_score*pred_recall_score)/(pred_precision_score + pred_recall_score),2)
    # pdb.set_trace()
    format_line = ' ' * 10
    white_space = ' '
    split_line = '-' * 60
    print("{}:".format(metric_type))
    print(split_line)
    print("          {}{}{}{}{}".format('|','{}{}{}'.format(format_line,'Pred',format_line),'|','{}{}{}'.format(format_line,'Prob',format_line),'|'))
    print(split_line)
    print("{}{}{}{}{}{}{}".format('acc:',white_space* (10 - len('acc:')),'|','{}{:.2f}{}'.format(format_line,pred_acc,format_line),'|','{}{:.2f}{}'.format(format_line,acc_score,format_line),'|'))
    print(split_line)
    print("{}{}{}{}{}{}{}".format('Precision:',white_space* (10 - len('Precision:')),'|','{}{:.2f}{}'.format(format_line,pred_precision_score,format_line),'|','{}{:.2f}{}'.format(format_line,precision_score,format_line),'|'))
    print(split_line)
    print("{}{}{}{}{}{}{}".format('Recall:',white_space* (10 - len('Recall:')),'|','{}{:.2f}{}'.format(format_line,pred_recall_score,format_line),'|','{}{:.2f}{}'.format(format_line,recall_score,format_line),'|'))
    print(split_line)
    # print("{}{}{}{}{}{}".format('AUROC',':','{}{}{}'.format(format_line,pred_auroc_score,format_line),'|','{}{}{}'.format(format_line,auroc_score,format_line),'|'))
    print("{}{}{}{}{}{}{}".format('F1:',white_space* (10 - len('F1:')),'|','{}{:.2f}{}'.format(format_line,pred_f1,format_line),'|','{}{:.2f}{}'.format(format_line,f1,format_line),'|'))
    print(split_line)
    print("Pred Confmat: \n",pred_confmat_data)
    print("Prob Confmat: \n",confmat_data)
    
    
def cal_metric_with_uncertainty(uncertainty,uncertainty_thresh,pred_all,prob_all,uncertainty_all,label_all):
    pred_all = flatten_list(pred_all)
    prob_all = flatten_list(prob_all)
    uncertainty_all = flatten_list(uncertainty_all)
    label_all = flatten_list(label_all)
    pred_all,prob_all,uncertainty_all,label_all = np.array(pred_all),np.array(prob_all),np.array(uncertainty_all),np.array(label_all)
    if uncertainty:
        # pred_all,prob_all,label_all,uncertainty_all = calculate_uncertainty(lit_model,test_loader,uncertainty)
        result_prob = prob_all[np.where(uncertainty_all <= uncertainty_thresh)[0],...]
        result_pred = pred_all[np.where(uncertainty_all <= uncertainty_thresh)[0],...]
        target = label_all[np.where(uncertainty_all <= uncertainty_thresh)[0],...]
    result_prob,target,result_pred = torch.tensor(prob_all),torch.tensor(label_all),torch.tensor(pred_all)
        
    _,target_single = torch.max(target,1)
    _,result_prob_single = torch.max(result_prob,1)
    # _,result_pred_single = torch.max(result_pred,1)
    acc = Accuracy(task="binary", num_classes=2)
    precision = Precision(task='binary',num_classes=2)
    auroc = AUROC(task = "binary")
    recall = Recall(task='binary',num_classes=2)
    confmat = ConfusionMatrix(task="binary", num_classes=2)
    acc_score = round(float(acc(result_prob,target).numpy()),2)
    pred_acc = round(float(acc(result_pred,target_single).numpy()),2)
    auroc_score = auroc(result_prob,target)
    pred_auroc_score = auroc(result_pred,target)
    precision_score = round(float(precision(result_prob_single,target_single).numpy()),2)
    pred_precision_score = round(float(precision(result_pred,target_single).numpy()),2)
    recall_score = round(float(recall(result_prob_single,target_single).numpy()),2)
    pred_recall_score = round(float(recall(result_pred,target_single).numpy()),2)
    confmat_data = confmat(result_prob_single,target_single).numpy()
    pred_confmat_data = confmat(result_pred,target_single).numpy()
    f1 = round((2*precision_score*recall_score)/(precision_score + recall_score),2)
    pred_f1 = round((2*pred_precision_score*pred_recall_score)/(pred_precision_score + pred_recall_score),2)
    # pdb.set_trace()
    format_line = ' ' * 10
    white_space = ' '
    split_line = '-' * 60
    print(split_line)
    print("          {}{}{}{}{}".format('|','{}{}{}'.format(format_line,'Pred',format_line),'|','{}{}{}'.format(format_line,'Prob',format_line),'|'))
    print(split_line)
    print("{}{}{}{}{}{}{}".format('acc:',white_space* (10 - len('acc:')),'|','{}{:.2f}{}'.format(format_line,pred_acc,format_line),'|','{}{:.2f}{}'.format(format_line,acc_score,format_line),'|'))
    print(split_line)
    print("{}{}{}{}{}{}{}".format('Precision:',white_space* (10 - len('Precision:')),'|','{}{:.2f}{}'.format(format_line,pred_precision_score,format_line),'|','{}{:.2f}{}'.format(format_line,precision_score,format_line),'|'))
    print(split_line)
    print("{}{}{}{}{}{}{}".format('Recall:',white_space* (10 - len('Recall:')),'|','{}{:.2f}{}'.format(format_line,pred_recall_score,format_line),'|','{}{:.2f}{}'.format(format_line,recall_score,format_line),'|'))
    print(split_line)
    # print("{}{}{}{}{}{}".format('AUROC',':','{}{}{}'.format(format_line,pred_auroc_score,format_line),'|','{}{}{}'.format(format_line,auroc_score,format_line),'|'))
    print("{}{}{}{}{}{}{}".format('F1:',white_space* (10 - len('F1:')),'|','{}{:.2f}{}'.format(format_line,pred_f1,format_line),'|','{}{:.2f}{}'.format(format_line,f1,format_line),'|'))
    print(split_line)
    print("Pred Confmat: \n",pred_confmat_data)
    print("Prob Confmat: \n",confmat_data)