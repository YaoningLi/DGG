import numpy as np
import os,logging
import cv2
import pickle
import yaml,json,copy
from PedestrianActionBenchmark.jaad_data import JAAD
from PedestrianActionBenchmark.pie_data import PIE
from PedestrianActionBenchmark.psi_data import PSI
from torch.utils.data import Dataset, random_split
import random
import torch
import torch.nn.functional as F
from utils import crop_scale, resample
    
def get_action_names(file_path = "data/action/ntu_actions.txt"):
    f = open(file_path, "r")
    s = f.read()
    actions = s.split('\n')
    action_names = []
    for a in actions:
        action_names.append(a.split('.')[1][1:])
    return action_names

def make_cam(x, img_shape):
    '''
        Input: x (M x T x V x C)
            img_shape (height, width)
    '''
    h, w = img_shape
    if w >= h:
        x_cam = x / w * 2 - 1
    else:
        x_cam = x / h * 2 - 1
    return x_cam

def coco2h36m(x):
    '''
        Input: x (M x T x V x C)
        
        COCO: {0-nose 1-Leye 2-Reye 3-Lear 4Rear 5-Lsho 6-Rsho 7-Lelb 8-Relb 9-Lwri 10-Rwri 11-Lhip 12-Rhip 13-Lkne 14-Rkne 15-Lank 16-Rank}
        
        H36M:
        0: 'root',
        1: 'rhip',
        2: 'rkne',
        3: 'rank',
        4: 'lhip',
        5: 'lkne',
        6: 'lank',
        7: 'belly',
        8: 'neck',
        9: 'nose',
        10: 'head',
        11: 'lsho',
        12: 'lelb',
        13: 'lwri',
        14: 'rsho',
        15: 'relb',
        16: 'rwri'
    '''
    y = np.zeros(x.shape)
    y[:,:,0,:] = (x[:,:,11,:] + x[:,:,12,:]) * 0.5
    y[:,:,1,:] = x[:,:,12,:]
    y[:,:,2,:] = x[:,:,14,:]
    y[:,:,3,:] = x[:,:,16,:]
    y[:,:,4,:] = x[:,:,11,:]
    y[:,:,5,:] = x[:,:,13,:]
    y[:,:,6,:] = x[:,:,15,:]
    y[:,:,8,:] = (x[:,:,5,:] + x[:,:,6,:]) * 0.5
    y[:,:,7,:] = (y[:,:,0,:] + y[:,:,8,:]) * 0.5
    y[:,:,9,:] = x[:,:,0,:]
    y[:,:,10,:] = (x[:,:,1,:] + x[:,:,2,:]) * 0.5
    y[:,:,11,:] = x[:,:,5,:]
    y[:,:,12,:] = x[:,:,7,:]
    y[:,:,13,:] = x[:,:,9,:]
    y[:,:,14,:] = x[:,:,6,:]
    y[:,:,15,:] = x[:,:,8,:]
    y[:,:,16,:] = x[:,:,10,:]
    return y
    
def random_move(data_numpy,
                angle_range=[-10., 10.],
                scale_range=[0.9, 1.1],
                transform_range=[-0.1, 0.1],
                move_time_candidate=[1]):
    data_numpy = np.transpose(data_numpy, (3,1,2,0)) # M,T,V,C-> C,T,V,M
    C, T, V, M = data_numpy.shape
    move_time = random.choice(move_time_candidate)
    node = np.arange(0, T, T * 1.0 / move_time).round().astype(int)
    node = np.append(node, T)
    num_node = len(node)
    A = np.random.uniform(angle_range[0], angle_range[1], num_node)
    S = np.random.uniform(scale_range[0], scale_range[1], num_node)
    T_x = np.random.uniform(transform_range[0], transform_range[1], num_node)
    T_y = np.random.uniform(transform_range[0], transform_range[1], num_node)
    a = np.zeros(T)
    s = np.zeros(T)
    t_x = np.zeros(T)
    t_y = np.zeros(T)
    # linspace
    for i in range(num_node - 1):
        a[node[i]:node[i + 1]] = np.linspace(
            A[i], A[i + 1], node[i + 1] - node[i]) * np.pi / 180
        s[node[i]:node[i + 1]] = np.linspace(S[i], S[i + 1], node[i + 1] - node[i])
        t_x[node[i]:node[i + 1]] = np.linspace(T_x[i], T_x[i + 1], node[i + 1] - node[i])
        t_y[node[i]:node[i + 1]] = np.linspace(T_y[i], T_y[i + 1], node[i + 1] - node[i])
    theta = np.array([[np.cos(a) * s, -np.sin(a) * s],
                    [np.sin(a) * s, np.cos(a) * s]])
    # perform transformation
    for i_frame in range(T):
        xy = data_numpy[0:2, i_frame, :, :]
        new_xy = np.dot(theta[:, :, i_frame], xy.reshape(2, -1))
        new_xy[0] += t_x[i_frame]
        new_xy[1] += t_y[i_frame]
        data_numpy[0:2, i_frame, :, :] = new_xy.reshape(2, V, M)
    data_numpy = np.transpose(data_numpy, (3,1,2,0)) # C,T,V,M -> M,T,V,C
    return data_numpy    

def human_tracking(x):
    M, T = x.shape[:2]
    if M==1:
        return x
    else:
        diff0 = np.sum(np.linalg.norm(x[0,1:] - x[0,:-1], axis=-1), axis=-1)        # (T-1, V, C) -> (T-1)
        diff1 = np.sum(np.linalg.norm(x[0,1:] - x[1,:-1], axis=-1), axis=-1)
        x_new = np.zeros(x.shape)
        sel = np.cumsum(diff0 > diff1) % 2
        sel = sel[:,None,None]
        x_new[0][0] = x[0][0]
        x_new[1][0] = x[1][0]
        x_new[0,1:] = x[1,1:] * sel + x[0,1:] * (1-sel)
        x_new[1,1:] = x[0,1:] * sel + x[1,1:] * (1-sel)
        return x_new
#os.chdir('/workspace')

Bone = [(0, 1), (1, 3), (2, 4), (3, 5), (4, 6), (5, 11), (6, 5), (7, 5), (8, 6),
        (9, 7), (10, 8), (11, 12), (12, 6), (13, 11), (14, 12), (15, 13), (16, 14)]

pairs_list = [(0, 1), (1, 3), (2, 4), (3, 5), (4, 6), (5, 11), (6, 5), (7, 5), (8, 6),
        (9, 7), (10, 8), (11, 12), (12, 6), (13, 11), (14, 12), (15, 13), (16, 14)]
pairs = np.array(pairs_list)

pose_3d_normal = {'train': {'x_mean':0.002322122521600198,'x_std':0.14194786584657643 ,'y_mean':0.024410217901928755,'y_std':0.22140076426687139, 
                  'z_mean':0.7839534643526263,'z_std':0.41409039730957},
                  'val':{'x_mean':4.131533692803546e-05,'x_std':0.2155800995397433 ,'y_mean':0.008007034659130824,'y_std':0.2559188276025135, 
                  'z_mean':0.7951827498093895,'z_std':0.4527793393509785},
                  'test':{'x_mean':4.131533692803546e-05,'x_std':0.2155800995397433 ,'y_mean':0.008007034659130824,'y_std':0.2559188276025135, 
                  'z_mean':0.7951827498093895,'z_std':0.4527793393509785
                  }}

class prepare_data(object):

    def __init__(self, args,dataset='PIE', balance=False,cache = True):
        """
        Initializes the data preparation class
        Args:
            dataset: Name of the dataset
            opts: Options for preparing data
        """

        self._dataset = dataset
        self._cache = cache
        self._generator = None
        self.balance = balance
        self.psi_data_root = args.get('psi_data_root', './data/PSI_raw')
        if 'PSI' in self._dataset:
            configs_default = 'PedestrianActionBenchmark/config_files/configs_psi.yaml'
            with open(configs_default, 'r') as f:
                configs = yaml.safe_load(f)
        else:
            configs_default ='PedestrianActionBenchmark/config_files/configs_default.yaml'
            with open(configs_default, 'r') as f:
                configs = yaml.safe_load(f)
            tte = configs['model_opts']['time_to_event'] if isinstance(configs['model_opts']['time_to_event'], int) else \
                configs['model_opts']['time_to_event'][1]
            configs['data_opts']['min_track_size'] = configs['model_opts']['obs_length'] + tte
            obs_iuput_type = ['box','speed','center']#args['multiput']
            obs_iuput_type.append('image')
            configs['model_opts']['obs_input_type'] = obs_iuput_type #['box','speed','center','image']
            configs['model_opts']['dataset'] = self._dataset.lower()
            configs['model_opts']['generator'] = False
            configs['data_opts']['sample_type'] = "all"
            configs['model_opts']['overlap'] = 0.5001
        self.configs = configs
        if 'PSI' in self._dataset:
            data_path = self._dataset
            self._data_raw = PSI(data_path=data_path)
            self.imdb = PSI(data_path=data_path)
        try: 
            if self._dataset == 'JAAD':
                with open("data/JAAD_data/beh_seq_train.pkl", 'rb') as f:
                    self.beh_seq_train = pickle.load(f)
                with open("data/JAAD_data/beh_seq_val.pkl", 'rb') as f:
                    self.beh_seq_val = pickle.load(f)
                with open("data/JAAD_data/beh_seq_test.pkl", 'rb') as f:
                    self.beh_seq_test = pickle.load(f)
            elif self._dataset == 'PIE':
                with open("data/PIE_data/beh_seq_train.pkl", 'rb') as f:
                    self.beh_seq_train = pickle.load(f)
                with open("data/PIE_data/beh_seq_val.pkl", 'rb') as f:
                    self.beh_seq_val = pickle.load(f)
                with open("data/PIE_data/beh_seq_test.pkl", 'rb') as f:
                    self.beh_seq_test = pickle.load(f)
            elif self._dataset == 'PSI2.0':
                with open("data/PSI_data/beh_seq_train.pkl", 'rb') as f:
                    self.beh_seq_train = pickle.load(f)
                with open("data/PSI_data/beh_seq_val.pkl", 'rb') as f:
                    self.beh_seq_val = pickle.load(f)
                with open("data/PSI_data/beh_seq_test.pkl", 'rb') as f:
                    self.beh_seq_test = pickle.load(f)
            elif self._dataset == 'PSI1.0':
                with open("data/PSI_data/beh_seq_train_1.0.pkl", 'rb') as f:
                    self.beh_seq_train = pickle.load(f)
                with open("data/PSI_data/beh_seq_val_1.0.pkl", 'rb') as f:
                    self.beh_seq_val = pickle.load(f)
                with open("data/PSI_data/beh_seq_test_1.0.pkl", 'rb') as f:
                    self.beh_seq_test = pickle.load(f)
        except:

            self.beh_seq_train = self.imdb.generate_data_trajectory_sequence('train', **configs['data_opts'])
            self.beh_seq_val = self.imdb.generate_data_trajectory_sequence('val', **configs['data_opts'])
            self.beh_seq_test = self.imdb.generate_data_trajectory_sequence('test', **configs['data_opts'])
            
            if cache:
                if not os.path.exists('data'):
                    os.makedirs('data')

                if self._dataset == 'JAAD':
                    if not os.path.exists('data/JAAD_data'):
                        os.makedirs('data/JAAD_data')
                    with open("data/JAAD_data/beh_seq_train.pkl", 'wb') as f:
                        pickle.dump(self.beh_seq_train, f)
                    with open("data/JAAD_data/beh_seq_val.pkl", 'wb') as f:
                        pickle.dump(self.beh_seq_val, f)
                    with open("data/JAAD_data/beh_seq_test.pkl", 'wb') as f:
                        pickle.dump(self.beh_seq_test, f)
                elif self._dataset == 'PIE':
                    if not os.path.exists('data/PIE_data'):
                        os.makedirs('data/PIE_data')
                    with open("data/PIE_data/beh_seq_train.pkl", 'wb') as f:
                        pickle.dump(self.beh_seq_train, f)
                    with open("data/PIE_data/beh_seq_val.pkl", 'wb') as f:
                        pickle.dump(self.beh_seq_val, f)
                    with open("data/PIE_data/beh_seq_test.pkl", 'wb') as f:
                        pickle.dump(self.beh_seq_test, f)
                elif self._dataset == 'PSI2.0':
                    if not os.path.exists('data/PSI_data'):
                        os.makedirs('data/PSI_data')
                    with open("data/PSI_data/beh_seq_train.pkl", 'wb') as f:
                        pickle.dump(self.beh_seq_train, f)
                    with open("data/PSI_data/beh_seq_val.pkl", 'wb') as f:
                        pickle.dump(self.beh_seq_val, f)
                    with open("data/PSI_data/beh_seq_test.pkl", 'wb') as f:
                        pickle.dump(self.beh_seq_test, f)
                elif self._dataset == 'PSI1.0':
                    if not os.path.exists('data/PSI_data'):
                        os.makedirs('data/PSI_data')
                    with open("data/PSI_data/beh_seq_train_1.0.pkl", 'wb') as f:
                        pickle.dump(self.beh_seq_train, f)
                    with open("data/PSI_data/beh_seq_val_1.0.pkl", 'wb') as f:
                        pickle.dump(self.beh_seq_val, f)
                    with open("data/PSI_data/beh_seq_test_1.0.pkl", 'wb') as f:
                        pickle.dump(self.beh_seq_test, f)
        
        self.train_data = self.get_data('train',self.beh_seq_train,self.configs['model_opts'])
        self.val_data = self.get_data('val',self.beh_seq_val,self.configs['model_opts'])
        self.test_data = self.get_data('test',self.beh_seq_test,self.configs['model_opts'])
        if self.balance:
            img_shape = {
                'PIE':1920,
                'PSI':1280
            }
            self.train_data = self.balance_data_samples(self.train_data,img_width=img_shape[dataset],balance_tag='crossing',opts=self.configs['model_opts'])
            
    def get_data_sequence(self, data_type, data_raw, opts):
            """
            Generates raw sequences from a given dataset
            Args:
                data_type: Split type of data, whether it is train, test or val
                data_raw: Raw tracks from the dataset
                opts:  Options for generating data samples
            Returns:
                A list of data samples extracted from raw data
                Positive and negative data counts
            """
            print('\n#####################################')
            print('Generating raw data')
            print('#####################################')
            d = {'center': data_raw['center'].copy(),
                'box': data_raw['bbox'].copy(),
                'ori_box': data_raw['bbox'].copy(),
                'ped_id': data_raw['pid'].copy(),
                'crossing': data_raw['activities'].copy(),
                'image': data_raw['image'].copy(),
                'pose':data_raw['pose'].copy(),
                # 'pose_3d':data_raw['pose_3d'].copy(),
                'pose_conf':data_raw['pose_conf'].copy()}

            balance = opts['balance_data'] if data_type == 'train' else False
            obs_length = opts['obs_length']
            time_to_event = opts['time_to_event']
            normalize = opts['normalize_boxes']

            try:
                d['speed'] = data_raw['obd_speed'].copy()
            except KeyError:
                d['speed'] = data_raw['vehicle_act'].copy()
                print('Jaad dataset does not have speed information')
                print('Vehicle actions are used instead')
            if balance:
                self.balance_data_samples(d, data_raw['image_dimension'][0])
            d['box_org'] = d['box'].copy()
            d['tte'] = []

            if isinstance(time_to_event, int):
                for k in d.keys():
                    for i in range(len(d[k])):
                        d[k][i] = d[k][i][- obs_length - time_to_event:-time_to_event]
                d['tte'] = [[time_to_event]]*len(data_raw['bbox'])
            else:
                overlap = opts['overlap'] # if data_type == 'train' else 0.0
                olap_res = obs_length if overlap == 0 else int((1 - overlap) * obs_length)
                olap_res = 1 if olap_res < 1 else olap_res
                for k in d.keys():
                    seqs = []
                    for seq in d[k]:
                        start_idx = len(seq) - obs_length - time_to_event[1]
                        end_idx = len(seq) - obs_length - time_to_event[0]
                        seqs.extend([seq[i:i + obs_length] for i in
                                    range(start_idx, end_idx + 1, olap_res)])
                    d[k] = seqs

                for seq in data_raw['bbox']:
                    start_idx = len(seq) - obs_length - time_to_event[1]
                    end_idx = len(seq) - obs_length - time_to_event[0]
                    d['tte'].extend([[len(seq) - (i + obs_length)] for i in
                                    range(start_idx, end_idx + 1, olap_res)])
            if normalize:
                for k in d.keys():
                    if k != 'tte':
                        if k != 'box' and k != 'center':
                            for i in range(len(d[k])):
                                d[k][i] = d[k][i][1:]
                        else:
                            for i in range(len(d[k])):
                                d[k][i] = np.subtract(d[k][i][1:], d[k][i][0]).tolist()
                    d[k] = np.array(d[k])
            else:
                for k in d.keys():
                    d[k] = np.array(d[k])

            d['crossing'] = np.array(d['crossing'])[:, 0, :]
            pos_count = np.count_nonzero(d['crossing'])
            neg_count = len(d['crossing']) - pos_count
            print("Negative {} and positive {} sample counts".format(neg_count, pos_count))

            return d, neg_count, pos_count

    def balance_data_samples(self, d, img_width, balance_tag='crossing',opts=None):
        """
        Balances the ratio of positive and negative data samples. The less represented
        data type is augmented by flipping the sequences
        Args:
            d: Sequence of data samples
            img_width: Width of the images
            balance_tag: The tag to balance the data based on
        """
        print("Balancing with respect to {} tag".format(balance_tag))
        gt_labels = [gt[0] for gt in d[balance_tag]]
        num_pos_samples = np.count_nonzero(np.array(gt_labels))
        num_neg_samples = len(gt_labels) - num_pos_samples

        # finds the indices of the samples with larger quantity
        if num_neg_samples == num_pos_samples:
            print('Positive and negative samples are already balanced')
        else:
            print('Unbalanced: \t Positive: {} \t Negative: {}'.format(num_pos_samples, num_neg_samples))
            if num_neg_samples > num_pos_samples:
                gt_augment = 1
            else:
                gt_augment = 0

            num_samples = len(d[balance_tag])
            for i in range(num_samples):
                if d[balance_tag][i][0][0] == gt_augment:
                    for k in d:
                        if k == 'center':
                            flipped = d[k][i].copy()
                            flipped = [[img_width - c[0], c[1]]
                                       for c in flipped]
                            d[k].append(flipped)
                        if k == 'box':
                            flipped = d[k][i].copy()
                            flipped = [np.array([img_width - b[2], b[1], img_width - b[0], b[3]])
                                       for b in flipped]
                            d[k].append(flipped)
                        if k == 'image':
                            flipped = d[k][i].copy()
                            flipped = [im.replace('.png', '_flip.png') for im in flipped]
                            d[k].append(flipped)
                        if 'pose' in k:
                            data = d[k][i]
                            left_joints = [4, 5, 6, 11, 12, 13]
                            right_joints = [1, 2, 3, 14, 15, 16]
                            flipped_data = copy.deepcopy(data)
                            flipped_data[..., 0] *= -1                                               # flip x of all joints
                            flipped_data[..., left_joints+right_joints, :] = flipped_data[..., right_joints+left_joints, :]
                            d[k].append(flipped_data)
                        if k in ['speed', 'ped_id', 'crossing', 'walking', 'looking']:
                            d[k].append(d[k][i].copy())
                            
            gt_labels = [gt[0] for gt in d[balance_tag]]
            num_pos_samples = np.count_nonzero(np.array(gt_labels))
            num_neg_samples = len(gt_labels) - num_pos_samples
            if num_neg_samples > num_pos_samples:
                rm_index = np.where(np.array(gt_labels) == 0)[0]
            else:
                rm_index = np.where(np.array(gt_labels) == 1)[0]

            # Calculate the difference of sample counts
            dif_samples = abs(num_neg_samples - num_pos_samples)
            # shuffle the indices
            np.random.seed(42)
            np.random.shuffle(rm_index)
            # reduce the number of indices to the difference
            rm_index = rm_index[0:dif_samples]

            # update the data
            for k in d:
                seq_data_k = d[k]
                d[k] = [seq_data_k[i] for i in range(0, len(seq_data_k)) if i not in rm_index]

            new_gt_labels = [gt[0] for gt in d[balance_tag]]
            num_pos_samples = np.count_nonzero(np.array(new_gt_labels))
            print('Balanced:\t Positive: %d  \t Negative: %d\n'
                  % (num_pos_samples, len(d[balance_tag]) - num_pos_samples))


    
    def get_data(self, data_type, data_raw, model_opts,cache=True):
        """
        Generates data train/test/val data
        Args:
            data_type: Split type of data, whether it is train, test or val
            data_raw: Raw tracks from the dataset
            model_opts: Model options for generating data
        Returns:
            A dictionary containing, data, data parameters used for model generation,
            effective dimension of data (the number of rgb images to be used calculated accorfing
            to the length of optical flow window) and negative and positive sample counts
        """
        try: 
            if self._dataset == 'JAAD':
                with open("data/JAAD_data/JAAD_{}.pkl".format(data_type), 'rb') as f:
                    dd = pickle.load(f)
            elif self._dataset == 'PIE':
                with open("data/PIE_data/PIE_{}.pkl".format(data_type), 'rb') as f:
                    dd = pickle.load(f)
            elif self._dataset == 'PSI2.0':
                with open("data/PSI_data/PSI2_{}.pkl".format(data_type), 'rb') as f:
                    dd = pickle.load(f)
            elif self._dataset == 'PSI1.0':
                with open("data/PSI_data/PSI1_{}.pkl".format(data_type), 'rb') as f:
                    dd = pickle.load(f)
        except:
            if 'PSI' in self._dataset:
                data_raw = self.imdb.generate_data(data_raw,data_type, **model_opts)
                video_ids = data_raw['video_id']
                ped_ids = data_raw['ped_id']
                frame_list = np.array(data_raw['frame'])
                bboxes = np.array(data_raw['bbox'])
                pose = np.array(data_raw['pose'])
                disagree_score = np.array(data_raw['disagree_score'])
                intention_binary = np.array(data_raw['intention_binary'])
                intention_prob = np.array(data_raw['intention_prob'])
                
                intention_binary = intention_binary[:,model_opts['observe_length']]
                pose = pose[:,:model_opts['observe_length']]
                frame_list = frame_list[:,:model_opts['observe_length']]
                bboxes = bboxes[:,:model_opts['observe_length']]
                
                speed_list = self.get_speed(data_type,video_ids,frame_list)
                center = np.array(self.get_center(bboxes))
                
                pos_count = np.count_nonzero(intention_binary)
                neg_count = len(intention_binary) - pos_count
                
                speed = np.array(speed_list)
                speed = speed[:,:,np.newaxis]
                _data = ((bboxes,speed,center),intention_binary)
                
                dd = {
                    'data': _data,
                    'pose': pose,
                    'ped_id': ped_ids,
                    'disagree_score':disagree_score,
                    'intention_prob':intention_prob,
                    'count': {'neg_count': neg_count, 'pos_count': pos_count}
                }
            else:
                self._generator = model_opts.get('generator', False)
                data_type_sizes_dict = {}
                process = model_opts.get('process', True)
                dataset = model_opts['dataset']
                data, neg_count, pos_count = self.get_data_sequence(data_type, data_raw, model_opts)

                data_type_sizes_dict['box'] = data['box'].shape[1:]
                if 'speed' in data.keys():
                    data_type_sizes_dict['speed'] = data['speed'].shape[1:]

                # Store the type and size of each image
                _data = []
                data_sizes = []
                data_types = []

                for d_type in model_opts['obs_input_type']:
                    if 'local' in d_type or 'context' in d_type:
                        features, feat_shape = self.get_context_data(model_opts, data, data_type, d_type)
                    elif 'poses_2d' in d_type:
                        path_to_pose, _ = get_path(save_folder='poses',
                                                dataset=dataset,
                                                save_root_folder='data/features')
                        features = get_pose(data['image'],
                                            data['ped_id'],
                                            data_type=data_type,
                                            file_path=path_to_pose,
                                            dataset=model_opts['dataset'])
                        feat_shape = features.shape[1:]
                    else:
                        features = data[d_type]
                        feat_shape = features.shape[1:]
                    _data.append(features)
                    data_sizes.append(feat_shape)
                    data_types.append(d_type)

                # create the final data file to be returned
                if self._generator:
                    _data = (DataGenerator(data=_data,
                                        labels=data['crossing'],
                                        data_sizes=data_sizes,
                                        process=process,
                                        global_pooling=self._global_pooling,
                                        input_type_list=model_opts['obs_input_type'],
                                        batch_size=model_opts['batch_size'],
                                        shuffle=data_type != 'test',
                                        to_fit=data_type != 'test'), data['crossing']) # set y to None
                else:
                    _data = (_data, data['crossing'])
                dd = {'data': _data,
                      'ori_bbox':data['ori_box'],
                        'ped_id': data['ped_id'],
                        'image': data['image'],
                        'tte': data['tte'],
                        'pose': data['pose'],
                        # 'pose_3d':data['pose_3d'],
                        'pose_conf':data['pose_conf'],
                        'data_params': {'data_types': data_types, 'data_sizes': data_sizes},
                        'count': {'neg_count': neg_count, 'pos_count': pos_count}}
            if cache:
                if not os.path.exists('data'):
                    os.makedirs('data')
                if self._dataset == 'JAAD':
                    if not os.path.exists('data/JAAD_data'):
                        os.makedirs('data/JAAD_data')
                    with open("data/JAAD_data/JAAD_{}.pkl".format(data_type), 'wb') as f:
                        pickle.dump(dd, f)
                elif self._dataset == 'PIE':
                    if not os.path.exists('data/PIE_data'):
                        os.makedirs('data/PIE_data')
                    with open("data/PIE_data/PIE_{}.pkl".format(data_type), 'wb') as f:
                        pickle.dump(dd, f)
                elif self._dataset == 'PSI2.0':
                    os.makedirs('data/PSI_data', exist_ok=True)
                    with open("data/PSI_data/PSI2_{}.pkl".format(data_type), 'wb') as f:
                        pickle.dump(dd, f)
                elif self._dataset == 'PSI1.0':
                    os.makedirs('data/PSI_data', exist_ok=True)
                    with open("data/PSI_data/PSI1_{}.pkl".format(data_type), 'wb') as f:
                        pickle.dump(dd, f)


        return dd
    
    def get_speed(self,data_type,video_names,frame_lists):
        speed_lists = []
        count = 0
        last_video_name = None
        last_cv_annotation = None
        for video_name,frame_list in zip(video_names,frame_lists):
            assert video_name[0] == video_name[-1]
            video_name = video_name[0]
            if last_video_name is None or last_video_name != video_name:
                last_video_name = video_name
                if self._dataset == 'PSI2.0':
                    if data_type == 'train' or data_type == 'val':
                        cv_annotation_path = os.path.join(self.psi_data_root, 'PSI2.0_TrainVal/annotations/cv_annotation/{}/cv_annotation.json'.format(video_name))
                    else:
                        cv_annotation_path = os.path.join(self.psi_data_root, 'PSI2.0_Test/annotations/cv_annotation/{}/cv_annotation.json'.format(video_name))
                else:
                    cv_annotation_path = os.path.join(self.psi_data_root, 'PSI2.0_TrainVal/annotations/cv_annotation/{}/cv_annotation.json'.format(video_name))
                with open(cv_annotation_path,'r') as f:
                    cv_annotation = json.load(f)
                f.close()
                last_cv_annotation = cv_annotation
            else:
                cv_annotation = last_cv_annotation
            video_name_ann = cv_annotation['video_name']
            assert video_name_ann == video_name
            speed_list = []
            video_ann = cv_annotation['frames']
            for i,frame_index in enumerate(frame_list):
                frame_key = 'frame_{}'.format(frame_index)
                current_frame_ann = video_ann[frame_key]
                speed_list.append(int(current_frame_ann['speed(km/hr)']))
            speed_lists.append(speed_list)
        return speed_lists
    
    def get_center(self,bboxes):
        
        def _get_center(bbox_list):
            center_list = []
            for bbox in bbox_list:
                assert len(bbox) == 4
                center_list.append([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2])
            
            assert len(center_list) == len(bbox_list)
            
            return center_list
        
        num_samples = bboxes.shape[0]
        center = []
        for i in range(num_samples):
            bbox_list = bboxes[i]
            center.append(_get_center(bbox_list))
            
        return center
                


class tabular_transformer(Dataset):
    # load the dataset
    def __init__(self,args,set_data,transform ="transform_1",data_type='PSI2.0',random_move=True, scale_range=[1,1],is_train=True):
        
        #args
        if args['model_type'] == 'trep':
            args['multiput'] = ['bbox', 'center', 'speed']
        elif args['model_type'] == 'motionbert':
            args['multiput'] = ['pose']
        elif args['model_type'] == 'two_branch':
            args['multiput'] = ['bbox', 'center', 'speed', 'pose']
        else:
            args.setdefault('multiput', ['pose'])
        
        if args['dataset'] == 'PSI':
            self.context_normalize = True
        else:
            self.context_normalize = False
        self.multiput = args['multiput']
        self.random_move = random_move
        self.scale_range = scale_range
        self.is_train = is_train
        if 'pose' in self.multiput[0]:
            self.pose_type = self.multiput[0].split('_')
        elif 'pose' in self.multiput[-1]:
            self.pose_type = self.multiput[-1].split('_')
        else:
            self.pose_type = 'context'
            
        if len(self.pose_type) == 2:
            self.pose_type = '3d'
        else:
            self.pose_type = '2d'
        if 'pose_model' in args.keys():
            self.pose_name = args['pose_model']['model_name']
        
        self.data_type = data_type
        y = set_data['data'][1]
        if self.is_train and args['loss'] == 'bce':
            self.bc = np.bincount(y[:,0])
            print(" bc:",self.bc)
        self.y_mat = np.zeros((len(y),2))
        
        self.y_mat[np.where(y==1)[0],1] = 1
        self.y_mat[np.where(y==0)[0],0] = 1
        self.y = self.y_mat
        if data_type == 'PIE':
            self.width = 1920
            self.height = 1080
        elif data_type == 'JAAD':
            self.width = 1920
            self.height = 1080
        elif data_type == 'PSI2.0':
            self.width = 1280
            self.height = 720
        self.bbox = set_data['data'][0][0]
        self.speed = set_data['data'][0][1]
        self.center = set_data['data'][0][2]
        if self.pose_type == '3d':
            self.pose = set_data['pose_3d']
            self.pose_conf = set_data['pose_3d_conf']
        else:
            self.pose = set_data['pose']
            self.pose_conf = set_data['pose_conf']
        # assert self.bbox.shape[1] == self.pose.shape[1]
        if self.data_type != 'PIE' and self.data_type != 'JAAD':
            self.ratio = self.get_ratio(self.bbox)

        print("neg count:{} pos count:{}".format(set_data['count']['neg_count'],set_data['count']['pos_count'])) 
        if transform == "transform_1":
            self.transform_1()
        
    def transform_1(self):
        if self.context_normalize:
            self.bbox,self.center = self.context_normalizer(self.bbox,self.center)
        if len(self.multiput) == 3:
            self.X = np.concatenate((self.bbox,self.speed,self.center),axis=2)
        elif len(self.multiput) == 4 or len(self.multiput) == 5:
            if 'PSI' in self.data_type:
                self.X = np.concatenate((self.bbox,self.speed,self.center,self.ratio),axis=2)
            else:
                self.X = np.concatenate((self.bbox,self.speed,self.center),axis=2)
        else:
            self.X = self.pose
        self.X = self.X.astype(np.float32)
    def __len__(self):
        'Denotes the total number of samples'
        assert len(self.pose) == len(self.X)
        return len(self.pose)

    def __getitem__(self, idx):
        if 'pose' in self.multiput or 'pose_3d' in self.multiput:
            pose = self.pose[idx]
            pose_conf = self.pose_conf[idx]
            pose = self.preprocess(pose,pose_conf)
            if self.random_move:
                pose = random_move(pose)
            if self.scale_range:
                pose = crop_scale(pose, scale_range=self.scale_range)
        else:
            pose = None
        
        if 'pose' in self.multiput[0]:
            return pose,self.y[idx]
        if pose is not None:
            return (self.X[idx],pose),self.y[idx]
        else:
            # print("self.X:{}, label:{}".format(self.X[idx],self.y[idx]))
            return self.X[idx], self.y[idx] 
        
    def preprocess(self,x,x_conf):
        np.random.seed(0)
        x = x[np.newaxis,...]
        x_conf = x_conf[np.newaxis,:,:,np.newaxis]
        motions = []
        resample_id = resample(ori_len=15, target_len=15, randomness=self.is_train)
        motion_cam = make_cam(x=x, img_shape=(self.height,self.width))
        motion_cam = human_tracking(motion_cam)
        motion_cam = coco2h36m(motion_cam)
        # motion_conf = sample['keypoint_score'][..., None]
        motion = np.concatenate((motion_cam[:,resample_id], x_conf[:,resample_id]), axis=-1)
        if motion.shape[0]==1:                                  # Single person, make a fake zero person
            fake = np.zeros(motion.shape)
            motion = np.concatenate((motion, fake), axis=0)
        motions = motion.astype(np.float32)
        
        return motions
    
def _resolve_prediction_path(root, candidates):
    for filename in candidates:
        path = os.path.join(root, filename)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        f"None of the expected prediction files were found in '{root}': {candidates}. "
        "Please run Stage 1/2 with --extract_mod first."
    )


def load_prediction(dataset, phase, model_type='two_branch', uncertainty=False, pred_tag=''):
    """Load extracted context-stream (trep) and fusion/pose-stream predictions for decision-level fusion."""
    root = f'./data/{dataset}_data'

    fusion_pred_candidates = [
        f'{model_type}_{phase}_prediction{pred_tag}_{uncertainty}.pkl',
        f'{model_type}_{phase}_prediction_{uncertainty}.pkl',
        f'{model_type}_{phase}_predictionv3_{uncertainty}.pkl',
    ]
    fusion_label_candidates = [
        f'{model_type}_{phase}_label{pred_tag}_{uncertainty}.pkl',
        f'{model_type}_{phase}_label_{uncertainty}.pkl',
        f'{model_type}_{phase}_labelv3_{uncertainty}.pkl',
    ]
    context_pred_candidates = [
        f'trep_{phase}_prediction_{uncertainty}.pkl',
        f'trep_{phase}_prediction_pl_{uncertainty}.pkl',
    ]
    context_label_candidates = [
        f'trep_{phase}_label_{uncertainty}.pkl',
        f'trep_{phase}_label_pl_{uncertainty}.pkl',
    ]

    two_branch_pred_path = _resolve_prediction_path(root, fusion_pred_candidates)
    with open(two_branch_pred_path, 'rb') as f:
        logging.info("Loading prediction: %s", two_branch_pred_path)
        pose_prediction = pickle.load(f)

    trep_pred_path = _resolve_prediction_path(root, context_pred_candidates)
    with open(trep_pred_path, 'rb') as f:
        logging.info("Loading prediction: %s", trep_pred_path)
        context_prediction = pickle.load(f)

    two_branch_label_path = _resolve_prediction_path(root, fusion_label_candidates)
    with open(two_branch_label_path, 'rb') as f:
        logging.info("Loading label: %s", two_branch_label_path)
        pose_label = pickle.load(f)

    trep_label_path = _resolve_prediction_path(root, context_label_candidates)
    with open(trep_label_path, 'rb') as f:
        logging.info("Loading label: %s", trep_label_path)
        context_label = pickle.load(f)
    
    pose_prediction = np.array(pose_prediction)
    context_prediction = np.array(context_prediction)
    
    pose_prediction = torch.from_numpy(pose_prediction)
    context_prediction = torch.from_numpy(context_prediction)
    
    new_pose = np.zeros((pose_prediction.shape[0],2))
    new_context = np.zeros((context_prediction.shape[0],2))
    pose_prediction = F.softmax(pose_prediction,dim=-1).numpy()
    context_prediction = F.softmax(context_prediction,dim=-1).numpy()
    
    new_label = []
    count_0 = 0
    count_1 = 0
    count_2 = 0
    select_index = []
    for i in range(context_prediction.shape[0]):
        c_out = context_prediction[i]
        p_out = pose_prediction[i]
        c_pred = np.argmax(c_out)
        p_pred = np.argmax(p_out)
        
        c_label = context_label[i]
        p_label = pose_label[i]
        c_truth = np.argmax(c_label)
        p_truth = np.argmax(p_label)
        assert p_truth == c_truth
        if c_pred == c_truth and p_pred != p_truth:
            new_label.append(0)
            count_0 += 1
            select_index.append(i)
        elif c_pred != c_truth and p_pred == p_truth:
            new_label.append(1)
            count_1 +=1
            select_index.append(i)
        else:
            count_2 += 1
            new_label.append(2)
    new_label = np.array(new_label)
    context_label = np.array(context_label)
    new_data = np.concatenate((context_prediction,pose_prediction),axis=-1)
    logging.info("0 class count:{} 1 class count:{},2 class count:{}".format(count_0,count_1,count_2))
    # if phase == 'train':
    #     new_data,new_label, context_label = new_data[select_index,:],new_label[select_index], context_label[select_index] 
    #     logging.info("after select data num:{}".format(new_data.shape[0]))
    #     select_index = np.array(select_index)
    return new_data,new_label, context_label    
    
