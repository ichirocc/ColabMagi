import os, numpy as np, tensorflow as tf
O='/tmp/bis'; rng=np.random.default_rng(0)
def conv(name, fn, shape, modes):
    f=tf.function(fn, input_signature=[tf.TensorSpec(shape, tf.float32)])
    for m in modes:
        c=tf.lite.TFLiteConverter.from_concrete_functions([f.get_concrete_function()], f)
        if m=='dyn8': c.optimizations=[tf.lite.Optimize.DEFAULT]
        if m=='fp16': c.optimizations=[tf.lite.Optimize.DEFAULT]; c.target_spec.supported_types=[tf.float16]
        if m in('int8','a16w8'):
            c.optimizations=[tf.lite.Optimize.DEFAULT]
            c.representative_dataset=lambda:([rng.standard_normal(shape).astype(np.float32)] for _ in range(16))
            c.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8] if m=='int8' else [tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8]
        open(f'{O}/{name}_{m}.tflite','wb').write(c.convert())
W=tf.constant(rng.standard_normal((64,64)).astype(np.float32)*.1)
K=tf.constant(rng.standard_normal((3,3,8,16)).astype(np.float32)*.1)
D=tf.constant(rng.standard_normal((3,3,16,1)).astype(np.float32)*.1)
conv('fc', lambda x: tf.nn.relu(tf.matmul(x,W)), (1,64), ['fp32','dyn8','fp16','int8','a16w8'])
conv('conv', lambda x: tf.nn.relu(tf.nn.conv2d(x,K,1,'SAME')), (1,32,32,8), ['fp32','dyn8','fp16','int8','a16w8'])
conv('dw', lambda x: tf.nn.depthwise_conv2d(x,D,[1,1,1,1],'SAME'), (1,32,32,16), ['fp32'])
def gru(x):  # unrolled tiny GRU like the detector: slice/FC/logistic/tanh/mul/add
    h=tf.zeros((1,64))
    for t in range(4):
        xt=tf.reshape(tf.slice(x,[0,t,0],[1,1,64]),(1,64))
        z=tf.sigmoid(tf.matmul(xt,W)+tf.matmul(h,W)); r=tf.sigmoid(tf.matmul(xt,W)-tf.matmul(h,W))
        n=tf.tanh(tf.matmul(xt,W)+r*tf.matmul(h,W)); h=(1-z)*n+z*h
    return h
conv('gru', gru, (1,4,64), ['fp32','fp16'])
conv('misc', lambda x: tf.math.rsqrt(tf.reduce_mean(tf.transpose(tf.pad(x,[[0,0],[1,1],[0,0]]),[0,2,1]),axis=-1)+1.), (1,16,64), ['fp32'])
print(sorted(os.listdir(O)))
