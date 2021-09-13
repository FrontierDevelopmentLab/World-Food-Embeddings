
https://wandb.ai/wfe/radiant_earth_models/runs/1gejnt14

python src/wfe/training_scripts/radiantearth_train.py --cache_path /wfe/data/rearth/cache/xtrain --learning_rate 0.005 --xblock_channels 8 --batch_size 32 --xblock_nblocks 5 --xblock_out_channels 8 --other_args '{"quantiles_to_separate": "0,20::60,100"}' --remodel_class RadiantEarth_XBlock_IntraTimeStepSimilarity --n_channels 13 --embedding_size 32


---
https://wandb.ai/wfe/radiant_earth_models/runs/27pzgsg1



Dear Noe,
We are considering participating in the above mentioned challenge.
The binary cross entropy evaluation uses a log on the probability assigned to the correct crop class for each field.
If the model assigns zero probability, the loss will be infinite.
How do you plan to deal with those cases?
thanks in advance
Raúl
