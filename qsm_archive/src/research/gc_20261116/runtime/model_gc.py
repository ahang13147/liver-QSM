from common_gc import *
from model_nf import load as nf_load,postprocess as nf_post
def load(code,seed,checkpoint=None):return nf_load('T00',seed,checkpoint or parent(seed))
def postprocess(code,field,prior,mask,spacing,b0):return nf_post('T00',field,prior,mask,spacing,b0)
