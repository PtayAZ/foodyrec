"""Use the pinned, unmodified upstream BM3; replace obsolete sparse-matrix construction only."""
import importlib
import json
import sys

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from foodyrec.paths import CODE_ROOT
from foodyrec.data.prepare import digest

VENDOR = CODE_ROOT / 'third_party/BM3'


def upstream():
    record = json.loads((VENDOR/'UPSTREAM.json').read_text(encoding='utf-8'))
    for name, sha in record['files_sha256'].items():
        if digest(VENDOR/name) != sha:
            raise ValueError('Pinned upstream file changed: '+name)
    if str(VENDOR/'src') not in sys.path:
        sys.path.insert(0, str(VENDOR/'src'))
    return importlib.import_module('models.bm3').BM3, record


class DatasetAdapter:
    def __init__(self, train, n_users, n_items):
        self.dataset = self
        self.n_users, self.n_items = n_users, n_items
        self.matrix = sp.coo_matrix((np.ones(len(train),dtype=np.float32),
            ([r['user_id'] for r in train], [r['item_id'] for r in train])), shape=(n_users,n_items))

    def get_user_num(self): return self.n_users
    def get_item_num(self): return self.n_items
    def inter_matrix(self, form='coo'): return self.matrix.asformat(form)


MISSING_IMAGE_HANDLING = ('opt-in: zero image vector for items without an image (no imputation); those rows are kept '
                          'exactly zero (gradient masked) and excluded from the image losses loss_v/loss_vt; '
                          'scoring uses ID/graph embeddings for every catalog item as upstream')


def create_bm3(train, n_users, n_items, feature_dir, batch_size=256, dim=64, image_mask=None):
    """image_mask: None (default, full BM3 needs an image for every item) or a bool array per item.

    A mask with missing items enables the opt-in masked path; the upstream loss is used unchanged
    when no item is missing.
    """
    original, provenance = upstream()

    class CompatibleBM3(original):
        image_present = None  # bool tensor over items; set only for the opt-in masked path

        def calculate_loss(self, interactions):
            if self.image_present is None:
                return super().calculate_loss(interactions)
            # Upstream BM3.calculate_loss with the two image terms averaged over items that have an image.
            u_online_ori, i_online_ori = self.forward()
            t_feat_online = self.text_trs(self.text_embedding.weight)
            v_feat_online = self.image_trs(self.image_embedding.weight)
            with torch.no_grad():
                u_target, i_target = u_online_ori.clone(), i_online_ori.clone()
                u_target = F.dropout(u_target, self.dropout)
                i_target = F.dropout(i_target, self.dropout)
                t_feat_target = F.dropout(t_feat_online.clone(), self.dropout)
                v_feat_target = F.dropout(v_feat_online.clone(), self.dropout)
            u_online, i_online = self.predictor(u_online_ori), self.predictor(i_online_ori)
            users, items = interactions[0], interactions[1]
            u_online, i_online = u_online[users, :], i_online[items, :]
            u_target, i_target = u_target[users, :], i_target[items, :]
            t_feat_online = self.predictor(t_feat_online)[items, :]
            t_feat_target = t_feat_target[items, :]
            loss_t = 1 - F.cosine_similarity(t_feat_online, i_target.detach(), dim=-1).mean()
            loss_tv = 1 - F.cosine_similarity(t_feat_online, t_feat_target.detach(), dim=-1).mean()
            present = self.image_present[items]
            if bool(present.any()):
                v_feat_online = self.predictor(v_feat_online)[items, :][present]
                loss_v = 1 - F.cosine_similarity(v_feat_online, i_target[present].detach(), dim=-1).mean()
                loss_vt = 1 - F.cosine_similarity(v_feat_online, v_feat_target[items, :][present].detach(), dim=-1).mean()
            else:
                loss_v = loss_vt = torch.zeros((), device=u_online.device)
            loss_ui = 1 - F.cosine_similarity(u_online, i_target.detach(), dim=-1).mean()
            loss_iu = 1 - F.cosine_similarity(i_online, u_target.detach(), dim=-1).mean()
            return (loss_ui + loss_iu).mean() + self.reg_weight * self.reg_loss(u_online_ori, i_online_ori) + \
                self.cl_weight * (loss_t + loss_v + loss_tv + loss_vt).mean()

        def get_norm_adj_mat(self, interaction_matrix):
            coo = interaction_matrix.tocoo()
            u = torch.tensor(coo.row, dtype=torch.long)
            i = torch.tensor(coo.col, dtype=torch.long)+self.n_users
            source, target = torch.cat([u,i]), torch.cat([i,u])
            degree = torch.bincount(source, minlength=self.n_users+self.n_items).float()
            inverse = (degree+1e-7).pow(-.5)
            values = inverse[source]*inverse[target]
            return torch.sparse_coo_tensor(torch.stack([source,target]), values,
                (self.n_users+self.n_items,)*2, check_invariants=True).coalesce()

    config = {'USER_ID_FIELD':'user_id','ITEM_ID_FIELD':'item_id','NEG_PREFIX':'neg_',
        'train_batch_size':batch_size,'device':'cpu','end2end':False,'is_multimodal_model':True,
        'data_path':str(feature_dir.parent)+'/', 'dataset':feature_dir.name,
        'vision_feature_file':'image.npy','text_feature_file':'text.npy',
        'embedding_size':dim,'n_layers':1,'reg_weight':.01,'cl_weight':2.0,'dropout':.3}
    model = CompatibleBM3(config, DatasetAdapter(train,n_users,n_items))
    if model.v_feat is None or model.t_feat is None:
        raise ValueError('Full BM3 requires both real modalities')
    if image_mask is not None:
        present = torch.as_tensor(np.asarray(image_mask, dtype=bool))
        if present.shape != (n_items,):
            raise ValueError('BM3 image mask does not cover the catalog')
        if not bool(present.all()):
            if bool(model.v_feat[~present].abs().sum() != 0) or bool((model.v_feat[present].norm(dim=1) == 0).any()):
                raise ValueError('BM3 masked images must be zero exactly where the image mask is false')
            model.image_present = present
            keep = present.to(model.image_embedding.weight.dtype).unsqueeze(1)
            model.image_embedding.weight.register_hook(lambda grad: grad * keep.to(grad.device))
            config['missing_image_handling'] = MISSING_IMAGE_HANDLING
            config['missing_image_items'] = int((~present).sum())
    return model, config, provenance
