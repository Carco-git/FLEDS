import itertools


class NewConf(object):
    # create the list of hyper-parameters to be replaced.
    to_be_replaced = dict(
        # general for world.
        on_cuda=[True],
        hostfile=["hostfile"],
        manual_seed=[9],
        same_seed_process=[False],
        # general for the training.
        track_time=[True],
        display_tracked_time=[True],
        # general for fl.
        data=["mnist"],
        data_dir=["./data"],
        checkpoint=["./results"],
        num_workers=[0],
        # fl clients
        arch=["simple_cnn"],
        complex_arch=["master=simple_cnn,worker=simple_cnn"],
        participation_ratio=[1.0],
        partition_data_conf=[
            "distribution=non_iid_dirichlet,non_iid_alpha=1.0,size_conf=1:1", "distribution=non_iid_dirichlet,non_iid_alpha=0.1,size_conf=1:1", "distribution=random,non_iid_alpha=0.0,size_conf=1:1",
        ],
        training_method=[
            "method=FedEvp",
            "method=FedEvolve",
        ],
        world_conf=["0,7,1,1,100"],
        n_comm_rounds=[50],
        local_n_epochs=[10],
        n_personalized_epochs=[1],
        evolving=[True],
        degree_increase=[15],
        num_domains=[10],
        n_clients=[20],
        lr=[0.005,0.001],
        personal_lr=[0.001],
        
        batch_size=[32],
        use_subset=[True],
        num_subset=[700],
        optimizer=["sgd"],
        experiment=["debug"],
        local_ratio=[1.0],
        mpi_path=[openmpi_build"]
    )


