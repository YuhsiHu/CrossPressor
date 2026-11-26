export CUDA_VISIBLE_DEVICES=0,1

python -m src.main +experiment=re10k \
    wandb.mode=disabled \
    dataset.view_sampler.num_context_views=12 \
    dataset.view_sampler.num_target_views=8 \
    data_loader.train.batch_size=1 \
    model.encoder.use_cluster=true \
    model.encoder.cluster_num=6 \
    checkpointing.load=null \
    checkpointing.resume=false \
    output_dir=outputs/train/re10k
