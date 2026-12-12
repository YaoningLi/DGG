import pickle
import os
import numpy as np
import json
import os
import time
import pickle
import argparse
from argparse import ArgumentParser

'''
Database organization

db = {
    'video_name': {
        'pedestrian_id': # track_id-#
        { 
            'frames': [0, 1, 2, ...], # target pedestrian appeared frames
            'cv_annotations': {
                'track_id': track_id, 
                'bbox': [xtl, ytl, xbr, ybr], 
            },
            'nlp_annotations': {
                vid_uid_pair: {'intent': [], 'description': [], 'key_frame': []},
                ...
            }
        }
    }
}
'''


def create_database(args):
    for split_name in ['train', 'val', 'test']:
        with open(args.video_splits) as f:
            datasplits = json.load(f)
        db_log = os.path.join(args.database_path, split_name + '_db_log.txt')
        with open(db_log, 'w') as f:
            f.write(f"Initialize {split_name} database \n")
            f.write(time.strftime("%d%b%Y-%Hh%Mm%Ss") + "\n")
        print("=================================create {} split".format(split_name))
        # 1. Init db
        db = init_db(sorted(datasplits[split_name]),split_name, db_log, args)
        # 2. get intent, remove missing frames
        update_db_annotations(db, split_name,db_log, args)
        # 3. cut sequences, remove early frames before the first key frame, and after last key frame
        #cut_sequence(db, db_log, args)

        database_name = 'intent_database_' + split_name + '.pkl'
        with open(os.path.join(args.database_path, database_name), 'wb') as fid:
            pickle.dump(db, fid)

    print("Finished collecting database!")


def add_ped_case(db, video_name, ped_name, nlp_vid_uid_pairs):
    if video_name not in db:
        db[video_name] = {}

    db[video_name][ped_name] = {  # ped_name is 'track_id' in cv-annotation
        'frames': None,  # [] list of frame_idx of the target pedestrian appear
        'cv_annotations': {
            'track_id': ped_name,
            'bbox': []  # [] list of bboxes, each bbox is [xtl, ytl, xbr, ybr]
        },
        'nlp_annotations': {
            # [vid_uid_pair: {'intent': [], 'description': [], 'key_frame': []}]
        }
    }
    for vid_uid in nlp_vid_uid_pairs:
        db[video_name][ped_name]['nlp_annotations'][vid_uid] = {
            'intent': [],
            'description': [],
            'key_frame': []
            # 0: not key frame (expanded from key frames with NLP annotations)
            # 1: key frame (labeled by NLP annotations)
        }



def init_db(video_list, split_name,db_log, args):
    db = {}
#     data_split = 'train' # 'train', 'val', 'test'
    dataroot = args.dataset_root_path
    # key_frame_folder = 'cognitive_annotation_key_frame'
    if args.dataset == 'PSI2.0':
        if split_name == 'train' or split_name == 'val':
          extended_folder = 'PSI2.0_TrainVal/annotations/cognitive_annotation_extended'
        else:
          extended_folder = 'PSI2.0_Test/annotations/cognitive_annotation_extended'
    elif args.dataset == 'PSI1.0':
        extended_folder = 'PSI1.0/annotations/cognitive_annotation_extended'

    for video_name in sorted(video_list):
        try:
            with open(os.path.join(dataroot, extended_folder, video_name, 'pedestrian_intent.json'), 'r') as f:
                annotation = json.load(f)
        except:
            with open(db_log, 'a') as f:
                f.write(f"Error loading {video_name} pedestrian intent annotation json \n")
            continue
        db[video_name] = {}
        for ped in annotation['pedestrians'].keys():
            cog_annotation = annotation['pedestrians'][ped]['cognitive_annotations']
            nlp_vid_uid_pairs = cog_annotation.keys()
            add_ped_case(db, video_name, ped, nlp_vid_uid_pairs)
    return db


def split_frame_lists(frame_list, bbox_list, threshold=60):
    # For a sequence of an observed pedestrian, split into slices based on missingframes
    frame_res = []
    bbox_res = []
    inds_res = []

    inds_split = [0]
    frame_split = [frame_list[0]]  # frame list
    bbox_split = [bbox_list[0]]  # bbox list
    for i in range(1, len(frame_list)):
        if frame_list[i] - frame_list[i - 1] == 1: # consistent
            inds_split.append(i)
            frame_split.append(frame_list[i])
            bbox_split.append(bbox_list[i])
        else:  # # next position frame is missing observed
            if len(frame_split) > threshold:  # only take the slices longer than threshold=max_track_length=60
                inds_res.append(inds_split)
                frame_res.append(frame_split)
                bbox_res.append(bbox_split)
                inds_split = []
                frame_split = []
                bbox_split = []
            else:  # ignore splits that are too short
                inds_split = []
                frame_split = []
                bbox_split = []
    # break loop when i reaches the end of list
    if len(frame_split) > threshold:  # reach the end
        inds_res.append(inds_split)
        frame_res.append(frame_split)
        bbox_res.append(bbox_split)

    return frame_res, bbox_res, inds_res


def get_intent_des(db, vname, pid, split_inds, cog_annt):
    # split_inds: the list of indices of the intent_annotations for the current split of pid in vname
    for vid_uid in cog_annt.keys():
        intent_list = cog_annt[vid_uid]['intent']
        description_list = cog_annt[vid_uid]['description']
        key_frame_list = cog_annt[vid_uid]['key_frame']

        nlp_vid_uid = vid_uid
        db[vname][pid]['nlp_annotations'][nlp_vid_uid]['intent'] = [intent_list[i] for i in split_inds]
        db[vname][pid]['nlp_annotations'][nlp_vid_uid]['description'] = [description_list[i] for i in split_inds]
        db[vname][pid]['nlp_annotations'][nlp_vid_uid]['key_frame'] = [key_frame_list[i] for i in split_inds]


def update_db_annotations(db, split_name,db_log, args):
    dataroot = args.dataset_root_path
    # key_frame_folder = 'cognitive_annotation_key_frame'
    if args.dataset == 'PSI2.0':
        if split_name == 'train' or split_name == 'val':
          extended_folder = 'PSI2.0_TrainVal/annotations/cognitive_annotation_extended'
        else:
          extended_folder = 'PSI2.0_Test/annotations/cognitive_annotation_extended'
    elif args.dataset == 'PSI1.0':
        extended_folder = 'PSI1.0/annotations/cognitive_annotation_extended'

    video_list = sorted(db.keys())
    for video_name in video_list:
        ped_list = list(db[video_name].keys())
        tracks = list(db[video_name].keys())
        try:
            with open(os.path.join(dataroot, extended_folder, video_name, 'pedestrian_intent.json'), 'r') as f:
                annotation = json.load(f)
        except:
            with open(db_log, 'a') as f:
                f.write(f"Error loading {video_name} pedestrian intent annotation json \n")
            continue

        for pedId in ped_list:
            observed_frames = annotation['pedestrians'][pedId]['observed_frames']
            observed_bboxes = annotation['pedestrians'][pedId]['cv_annotations']['bboxes']
            cog_annotation = annotation['pedestrians'][pedId]['cognitive_annotations']
            if len(observed_frames) == observed_frames[-1] - observed_frames[0] + 1: # no missing frames
                threshold = args.max_track_size # 16 for intent/driving decision; 60 for trajectory
                if len(observed_frames) > threshold:
                    cv_frame_list = observed_frames
                    cv_frame_box = observed_bboxes
                    db[video_name][pedId]['frames'] = cv_frame_list
                    db[video_name][pedId]['cv_annotations']['bbox'] = cv_frame_box
                    get_intent_des(db, video_name, pedId, [*range(len(observed_frames))], cog_annotation)
                else: # too few frames observed
                    # print("Single ped occurs too short.", video_name, pedId, len(observed_frames))
                    with open(db_log, 'a') as f:
                        f.write(f"Single ped occurs too short. {video_name}, {pedId}, {len(observed_frames)} \n")
                    del db[video_name][pedId]
            else: # missing frames exist
                with open(db_log, 'a') as f:
                    f.write(f"missing frames bbox noticed! , {video_name}, {pedId}, {len(observed_frames)}, frames observed from , {observed_frames[-1] - observed_frames[0] + 1} \n")
                threshold = args.max_track_size  # 60
                cv_frame_list, cv_frame_box, cv_split_inds = split_frame_lists(observed_frames, observed_bboxes, threshold)
                if len(cv_split_inds) == 0:
                    with open(db_log, 'a') as f:
                        f.write(f"{video_name}, {pedId}, After removing missing frames, no split left! \n")

                    del db[video_name][pedId]
                elif len(cv_split_inds) == 1:
                    db[video_name][pedId]['frames'] = cv_frame_list[0]
                    db[video_name][pedId]['cv_annotations']['bbox'] = cv_frame_box[0]
                    get_intent_des(db, video_name, pedId, cv_split_inds[0], cog_annotation)
                else:
                    # multiple splits left after removing missing box frames
                    with open(db_log, 'a') as f:
                        f.write(f"{len(cv_frame_list)} splits: , {[len(s) for s in cv_frame_list]} \n")
                    nlp_vid_uid_pairs = db[video_name][pedId]['nlp_annotations'].keys()
                    for i in range(len(cv_frame_list)):
                        ped_splitId = pedId + '-' + str(i)
                        add_ped_case(db, video_name, ped_splitId, nlp_vid_uid_pairs)
                        db[video_name][ped_splitId]['frames'] = cv_frame_list[i]
                        db[video_name][ped_splitId]['cv_annotations']['bbox'] = cv_frame_box[i]
                        get_intent_des(db, video_name, ped_splitId, cv_split_inds[i], cog_annotation)
                        if len(db[video_name][ped_splitId]['nlp_annotations'][list(db[video_name][ped_splitId]['nlp_annotations'].keys())[0]]['intent']) == 0:
                            raise Exception("ERROR!")
                    del db[video_name][pedId] # no pedestrian list left, remove this video
            tracks.remove(pedId)
        if len(db[video_name].keys()) < 1: # has no valid ped sequence! Remove this video!")
            with open(db_log, 'a') as f:
                f.write(f"!!!!! Video, {video_name}, has no valid ped sequence! Remove this video! \n")
            del db[video_name]
        if len(tracks) > 0:
            with open(db_log, 'a') as f:
                f.write(f"{video_name} missing pedestrians annotations: {tracks}  \n")

class PSI(object):
    def __init__(self,data_path=''):
        self.data_path = data_path
    
    def create_database(self,phase,**opts):
        pass 
    
    def generate_data_trajectory_sequence(self,phase, **opts):
        database = self.create_database(phase,opts)
        return database
    
    def generate_data(self,imdb_data,phase, **opts):
            

        d_seq = self.generate_data_sequence(imdb_data,**opts)
        
        d = self.get_tracks(phase,d_seq,**opts)
        return d
    
    def generate_data_sequence(self,database,**opts):
        intention_prob = []
        intention_binary = []
        frame_seq = []
        pids_seq = []
        video_seq = []
        box_seq = []
        sk_seq = []
        description_seq = []
        disagree_score_seq = []

        video_ids = sorted(database.keys())
        for video in sorted(video_ids): # video_name: e.g., 'video_0001'
            for ped in sorted(database[video].keys()): # ped_id: e.g., 'track_1'
                if len(database[video][ped]['frames']) <= 0:
                    print("video id:{} ped id:{}".format(video,ped))
                    continue
                frame_seq.append(database[video][ped]['frames'])
                box_seq.append(database[video][ped]['cv_annotations']['bbox'])
                sk_seq.append(database[video][ped]['pose'])
                
                n = len(database[video][ped]['frames'])
                pids_seq.append([ped] * n)
                video_seq.append([video] * n)
                intents, probs, disgrs, descripts = self.get_intent(database, video, ped,**opts)
                intention_prob.append(probs)
                intention_binary.append(intents)
                disagree_score_seq.append(disgrs)
                description_seq.append(descripts)

        return {
            'frame': frame_seq,
            'bbox': box_seq,
            'pose':sk_seq,
            'intention_prob': intention_prob,
            'intention_binary': intention_binary,
            'ped_id': pids_seq,
            'video_id': video_seq,
            'disagree_score': disagree_score_seq,
            'description': description_seq
        }
        
    def get_intent(self,database,video_name,ped_id,**opts):
        prob_seq = []
        intent_seq = []
        disagree_seq = []
        description_seq = []
        n_frames = len(database[video_name][ped_id]['frames'])

        if opts['intent_type'] == 'major' or opts['intent_type'] == 'soft_vote':
            vid_uid_pairs = sorted((database[video_name][ped_id]['nlp_annotations'].keys()))
            n_users = len(vid_uid_pairs)
            for i in range(n_frames):
                labels = [database[video_name][ped_id]['nlp_annotations'][vid_uid]['intent'][i] for vid_uid in vid_uid_pairs]
                descriptions = [database[video_name][ped_id]['nlp_annotations'][vid_uid]['description'][i] for vid_uid in vid_uid_pairs]

                if opts['intent_num'] == 3: # major 3 class, use cross-entropy loss
                    uni_lbls, uni_cnts = np.unique(labels, return_counts=True)
                    intent_binary = uni_lbls[np.argmax(uni_cnts)]
                    if intent_binary == 'not_cross':
                        intent_binary = 0
                    elif intent_binary == 'not_sure':
                        intent_binary = 1
                    elif intent_binary == 'cross':
                        intent_binary = 2
                    else:
                        raise Exception("ERROR intent label from database: ", intent_binary)

                    intent_prob = np.max(uni_cnts) / n_users
                    prob_seq.append(intent_prob)
                    intent_seq.append(intent_binary)
                    disagree_seq.append(1 - intent_prob)
                    description_seq.append(descriptions)
                elif opts['intent_num'] == 2: # only counts labels not "not-sure", but will involve issues if all annotators are not-sure.
                    raise Exception("Sequence processing not implemented!")
                else:
                    pass
        elif opts['intent_type'] == 'mean':
            vid_uid_pairs = sorted((database[video_name][ped_id]['nlp_annotations'].keys()))
            n_users = len(vid_uid_pairs)
            for i in range(n_frames):
                labels = [database[video_name][ped_id]['nlp_annotations'][vid_uid]['intent'][i] for vid_uid in vid_uid_pairs]
                descriptions = [database[video_name][ped_id]['nlp_annotations'][vid_uid]['description'][i] for vid_uid in vid_uid_pairs]

                if opts['intent_num'] == 2:
                    for j in range(len(labels)):
                        if labels[j] == 'not_sure':
                            labels[j] = 0.5
                        elif labels[j] == 'not_cross':
                            labels[j] = 0
                        elif labels[j] == 'cross':
                            labels[j] = 1
                        else:
                            raise Exception("Unknown intent label: ", labels[j])
                    # [0, 0.5, 1]
                    intent_prob = np.mean(labels)
                    intent_binary = 0 if intent_prob < 0.5 else 1
                    prob_seq.append(intent_prob)
                    intent_seq.append(intent_binary)
                    disagree_score = sum([1 if lbl != intent_binary else 0 for lbl in labels]) / n_users
                    # print(f'disagree score:{disagree_score}')
                    disagree_seq.append(disagree_score)
                    description_seq.append(descriptions)

        return intent_seq, prob_seq, disagree_seq, description_seq
    
    def get_tracks(self,phase,data,**opts):
        if phase == 'train' or phase == 'val':
            overlap = opts['trainval_overlap']
        else:
            overlap = opts['test_overlap']
            
        seq_len = opts['max_track_size']
        observe_length = opts['observe_length']
        
        overlap_stride = observe_length if overlap == 0 else \
        int((1 - overlap) * observe_length)
        
        overlap_stride = 1 if overlap_stride < 1 else overlap_stride
        print("over_stride:",overlap_stride)
        d_types = ['video_id', 'ped_id', 'frame', 'bbox','pose', 'intention_binary', 'intention_prob', 'disagree_score', 'description']
        
        d = {}

        for k in d_types:
            d[k] = data[k]

        for k in d.keys():
            # print(k, len(d[k]))
            # frame/bbox/intention_binary/reason_feats
            tracks = []
            for track_id in range(len(d[k])):
                track = d[k][track_id]
                ''' There are some sequences not adjacent '''
                frame_list = data['frame'][track_id]
                if len(frame_list) < seq_len: #60:
                    print('too few frames: ', d['video_id'][track_id][0], d['ped_id'][track_id][0])
                    continue
                splits = []
                start = -1
                for fid in range(len(frame_list) - 1):
                    if start == -1:
                        start = fid  # frame_list[f]
                    if frame_list[fid] + 1 == frame_list[fid + 1]:
                        if fid + 1 == len(frame_list) - 1:
                            splits.append([start, fid + 1])
                        continue
                    else:
                        # current f is the end of current piece
                        splits.append([start, fid])
                        start = -1
                if len(splits) != 1:
                    print('NOT one missing split found: ', splits)
                    raise Exception()
                else: # len(splits) == 1, No missing frames from the database.
                    pass
                sub_tracks = []
                for spl in splits:
                    # explain the boundary:  end_idx - (15-1=14 gap) + cover last idx
                    for i in range(spl[0], spl[1] - (seq_len - 1) + 1, overlap_stride):
                        sub_tracks.append(track[i:i + seq_len])
                tracks.extend(sub_tracks)

            # d[k] = np.array(tracks)
            d[k] = tracks
        return d
            
        