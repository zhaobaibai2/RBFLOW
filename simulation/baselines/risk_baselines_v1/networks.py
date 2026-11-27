"""Functional JAX networks and serializable optimizers. No PyTorch dependency.

Original glue for the Task V1 ports; method/source mappings are in SOURCES.json.
All state (including optimizer, target and normalization state) is a plain pytree.
"""
import jax
import jax.numpy as jnp


def mlp_init(key, sizes, final_scale=1.):
    keys = jax.random.split(key, len(sizes)-1)
    return tuple(dict(w=jax.random.uniform(k, (a,b), minval=-1., maxval=1.)
                      * jnp.sqrt(6./(a+b)) * (final_scale if i==len(keys)-1 else 1.),
                      b=jnp.zeros((b,), jnp.float32))
                 for i,(k,a,b) in enumerate(zip(keys,sizes[:-1],sizes[1:])))


def dense(p, x):
    return x @ p['w'] + p['b']


def mlp(p, x, activation='relu'):
    for layer in p[:-1]:
        x=dense(layer,x)
        x=(jax.nn.relu(x) if activation=='relu' else x*jnp.tanh(jax.nn.softplus(x)))
    return dense(p[-1],x)


def l1norm(x):
    return x/jnp.maximum(jnp.mean(jnp.abs(x),axis=-1,keepdims=True),1e-8)


def symlog(x): return jnp.sign(x)*jnp.log1p(jnp.abs(x))
def symexp(x): return jnp.sign(x)*jnp.expm1(jnp.abs(x))


def adam_init(p):
    zeros=jax.tree_util.tree_map(jnp.zeros_like,p)
    return dict(n=jnp.int32(0),m=zeros,v=zeros)


def adam(p,g,opt,lr):
    n=opt['n']+1
    m=jax.tree_util.tree_map(lambda a,b:.9*a+.1*b,opt['m'],g)
    v=jax.tree_util.tree_map(lambda a,b:.999*a+.001*b*b,opt['v'],g)
    updated=jax.tree_util.tree_map(lambda x,a,b:x-lr*(a/(1-.9**n))
        /(jnp.sqrt(b/(1-.999**n))+1e-8),p,m,v)
    return updated,dict(n=n,m=m,v=v)


def ema(old,new,tau):
    return jax.tree_util.tree_map(lambda a,b:(1-tau)*a+tau*b,old,new)


def normalizer_init(dim):
    return dict(count=jnp.float32(0),mean=jnp.zeros(dim),m2=jnp.zeros(dim))


def normalize(norm,x):
    var=norm['m2']/jnp.maximum(norm['count'],1.)
    # The first collection uses the Task V1's existing encoded observations.
    return jnp.where(norm['count']>1,jnp.clip((x-norm['mean'])/jnp.sqrt(var+1e-6),-10.,10.),x)


def normalizer_update(norm,x):
    count=jnp.float32(len(x)); mean=jnp.mean(x,axis=0)
    m2=jnp.sum((x-mean)**2,axis=0); delta=mean-norm['mean']; total=norm['count']+count
    return dict(count=total,mean=norm['mean']+delta*count/total,
                m2=norm['m2']+m2+delta**2*norm['count']*count/total)


def masked_mean(x,mask):
    return jnp.sum(x*mask)/jnp.maximum(jnp.sum(mask),1.)


def categorical_mean(logits,low,high):
    atoms=jnp.linspace(low,high,logits.shape[-1])
    return symexp(jnp.sum(jax.nn.softmax(logits)*atoms,axis=-1))


def categorical_loss(logits,target,low,high):
    count=logits.shape[-1]
    index=(jnp.clip(symlog(target),low,high)-low)*(count-1)/(high-low)
    left=jnp.floor(index).astype(jnp.int32); right=jnp.minimum(left+1,count-1)
    frac=index-left
    labels=(1-frac[...,None])*jax.nn.one_hot(left,count)+frac[...,None]*jax.nn.one_hot(right,count)
    return -jnp.sum(labels*jax.nn.log_softmax(logits),axis=-1)
