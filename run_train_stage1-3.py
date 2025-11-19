# coding=utf8
import collections
import copy
import json
import os
import sys
import yaml
import torch
import shutil
import math
import random
import accelerate
import pickle
import lmdb
import zlib
import base64
import numpy as np
import torch.nn.functional as F
from loguru import logger
from torch.utils.data import DataLoader, Dataset
from transformers import get_scheduler, AutoTokenizer
from accelerate import Accelerator
from accelerate.utils import set_seed, ProjectConfiguration
from tqdm import tqdm
from typing import List, Union, Dict, Optional, Literal
from os.path import join
from torch.optim import AdamW
from models.modeling_qwen3_jasper import JasperV2Encoder
from pydantic import BaseModel
from sklearn.preprocessing import normalize


class TeacherVector(BaseModel):
    name: str
    prompt_template: str
    compressed_vector: str


class Instance(BaseModel):
    text: str
    text_type: Literal["q", "s", "p"]
    lang: str
    teacher_vectors: Optional[Dict[str, TeacherVector]]

    @staticmethod
    def decompress_vector(compressed_arr: str) -> bytes:
        decompressed_bytes = zlib.decompress(base64.b64decode(compressed_arr.encode("ascii")))
        return decompressed_bytes

    def get_prompted_text(self, teacher_name: str):
        prompted_text = self.teacher_vectors[teacher_name].prompt_template.replace("<|TEXT_PLACEHOLDER|>", self.text)
        return prompted_text

    def get_teacher_vector(self, teacher_name: str):
        vector = np.frombuffer(
            Instance.decompress_vector(self.teacher_vectors[teacher_name].compressed_vector), dtype=np.float32
        ).reshape(1, -1)
        return vector

    def get_prompted_text_and_vector(self, teacher_name: str):
        prompted_text = self.get_prompted_text(teacher_name)
        vector = self.get_teacher_vector(teacher_name)
        return prompted_text, vector


class DistillationDataset_LMDB_RANDOM_ACCESS(Dataset):
    def __init__(self, file_path_list_or_dir: Union[List[str], str]):
        if isinstance(file_path_list_or_dir, str):
            file_path_list = []
            for name in os.listdir(file_path_list_or_dir):
                if not name.endswith('-lock'):
                    continue
                file_path_list.append(join(file_path_list_or_dir, name[:-5]))
        else:
            file_path_list = file_path_list_or_dir
        file_path_list.sort()
        random.seed(seed)
        random.shuffle(file_path_list)
        # file_path_list = file_path_list[:30]
        self.lmdb_env_list = [
            lmdb.open(file_path, readonly=True, readahead=False, subdir=False, lock=False)
            for file_path in file_path_list
        ]
        self.lmdb_txn_list = [lmdb_env.begin(write=False, buffers=True) for lmdb_env in self.lmdb_env_list]
        self.num_data_of_env = [lmdb_env.stat()["entries"] for lmdb_env in self.lmdb_env_list]
        self.num_all_data = sum(self.num_data_of_env)
        self.accumulation_numbers = [sum(self.num_data_of_env[:idx + 1]) for idx in range(len(self.num_data_of_env))]
        if accelerator.is_main_process:
            logger.info(f"file_path_list:{file_path_list}")
            logger.info(f"number of data:{self.num_all_data}")

    def __len__(self):
        return self.num_all_data

    def __getitem__(self, item):
        for env_idx, accum_num in enumerate(self.accumulation_numbers):
            if item < accum_num:
                break
        txn = self.lmdb_txn_list[env_idx]
        item -= self.accumulation_numbers[env_idx - 1] if env_idx > 0 else 0
        data_item = pickle.loads(bytes(txn.get(f"{item}".encode())))
        return Instance(**data_item)


def collate_fn_jasper_v2(batch: List[Instance]):
    # TODO 存在定制化操作
    texts, embs1, embs2 = [], [], []
    for item in batch:
        text, vec1 = item.get_prompted_text_and_vector("Qwen3-Embedding-8B")
        _, vec2 = item.get_prompted_text_and_vector("QZhou-Embedding")
        embs1.append(vec1)
        embs2.append(vec2)
        texts.append(text)
    embs1 = np.vstack(embs1)
    embs2 = np.vstack(embs2)

    embs1 = normalize(embs1[:, :1024])
    embs2 = normalize(embs2[:, 0 * 1024:1 * 1024] + embs2[:, 1 * 1024:2 * 1024] + embs2[:, 2 * 1024:3 * 1024])
    teacher_vectors = normalize(np.hstack((embs1, embs2)))
    ipt = tokenizer(
        texts,
        padding=padding,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    ipt["teacher_vectors"] = torch.from_numpy(teacher_vectors)
    return ipt


def save_model():
    # 正常的保存路径，用来继续训练
    checkpoint_dir = join(output_dir, f"step_{completed_steps}")
    accelerator.save_state(checkpoint_dir, safe_serialization=True)

    # 针对sentence-transformer的版本进行一次存储，方便直接加载使用
    checkpoint_dir_st = join(checkpoint_dir, f"st_step_{completed_steps}")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        logger.info(f"save model to: {checkpoint_dir_st}")
        tokenizer.save_pretrained(checkpoint_dir_st)
        accelerator.unwrap_model(model).model.save_pretrained(checkpoint_dir_st)
        # torch.save(optimizer.state_dict(), join(checkpoint_dir, "optimizer.bin"))
        # do some modifications for using sentence-transformer
        shutil.copy("./models/modeling_qwen3_jasper.py", join(checkpoint_dir_st, "modeling_qwen3_jasper.py"))
        shutil.copy("./models/custom_st.py", join(checkpoint_dir_st, "custom_st.py"))
        ## config.json
        with open(join(checkpoint_dir_st, "config.json"), "r", encoding="utf8") as fr:
            di = json.load(fr)
        if "_name_or_path" in di:
            di.pop("_name_or_path")
        di["architectures"] = ["JasperV2Encoder"]
        di["auto_map"] = {"AutoModel": "modeling_qwen3_jasper.JasperV2Encoder"}
        with open(join(checkpoint_dir_st, "config.json"), "w", encoding="utf8") as fw:
            json.dump(di, fw, ensure_ascii=False, indent=4)

        ## modules.json
        with open(join(checkpoint_dir_st, "modules.json"), "w", encoding="utf8") as fw:
            modules_data = [
                {
                    "idx": 0,
                    "name": "0",
                    "path": "",
                    "type": "custom_st.JasperTransformer"
                },
                {
                    "idx": 1,
                    "name": "1",
                    "path": "1_Normalize",
                    "type": "sentence_transformers.models.Normalize"
                }
            ]
            json.dump(modules_data, fw, ensure_ascii=False, indent=4)
        ## sentence_bert_config.json
        with open(join(checkpoint_dir_st, "sentence_bert_config.json"), "w", encoding="utf8") as fw:
            modules_data = {
                "max_seq_length": 1024 * 32,
                "do_lower_case": False,
                "tokenizer_args": {
                    "padding_side": "left"
                }
            }
            json.dump(modules_data, fw, ensure_ascii=False, indent=4)


class ModelWrapper(torch.nn.Module):
    def __init__(self, model_dir, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # TODO 按需修改
        self.model = JasperV2Encoder.from_pretrained(
            model_dir,
            attn_implementation=attn_implementation,
            ignore_mismatched_sizes=True,
        )

    def forward(self, ipt: Dict):
        student_vectors = self.model(**ipt)
        return F.normalize(student_vectors, p=2, dim=1)


def get_score_diff(vectors):
    scores = torch.matmul(vectors, vectors.T)
    scores = scores[torch.triu(torch.ones_like(scores), diagonal=1).bool()]
    score_diff = scores.reshape((1, -1)) - scores.reshape((-1, 1))
    score_diff = score_diff[torch.triu(torch.ones_like(score_diff), diagonal=1).bool()]
    return score_diff


if __name__ == "__main__":
    # read the configration
    with open(sys.argv[1].strip(), "r", encoding="utf8") as fr:
        conf = yaml.safe_load(fr)
    model_dir = conf["model_dir"]
    resume_model_dir = conf.get("resume_model_dir")
    attn_implementation = conf["attn_implementation"]
    max_length = conf["max_length"]
    output_dir = conf["output_dir"]
    save_steps = conf["save_steps"]
    batch_size = conf["batch_size"]
    project_name = conf["project_name"]
    log_with = conf["log_with"]
    log_init_kwargs = conf["log_init_kwargs"]
    file_path_list_or_dir = conf["file_path_list_or_dir"]
    print_debug_info_prob = conf["print_debug_info_prob"]
    gradient_accumulation_steps = conf["gradient_accumulation_steps"]
    num_train_epochs = conf["num_train_epochs"]
    lr_scheduler_type = conf["lr_scheduler_type"]
    shuffle_data = conf["shuffle_data"]
    padding = conf["padding"]
    used_loss = set(conf["used_loss"].split(";"))
    continue_train = conf.get("continue_train", False)
    scheduler_kwargs = conf.get("scheduler_kwargs", {})

    seed = conf["seed"]

    # TODO below variable should be in config.yaml
    num_workers = 8
    # initialize accelerator
    accelerator = Accelerator(
        project_config=ProjectConfiguration(
            project_dir=output_dir,
            logging_dir=join(output_dir, "logs"),
        ),
        gradient_accumulation_steps=gradient_accumulation_steps,
        log_with=log_with,
        kwargs_handlers=[
            accelerate.DistributedDataParallelKwargs(find_unused_parameters=False)]
    )

    # output_dir and sth
    with accelerator.main_process_first():
        if accelerator.is_main_process:
            os.makedirs(output_dir, exist_ok=True)
            os.makedirs(join(output_dir, "logs/wandb_logs"), exist_ok=True)
            logger.add(
                join(output_dir, "train_logs.txt"),
                level="DEBUG",
                compression="zip",
                rotation="500 MB",
                # format="{message}"
            )
            shutil.copy(sys.argv[1].strip(), join(output_dir, "train_config.yml"))
            shutil.copy(os.path.abspath(__file__), join(output_dir, "train_script.py"))

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        logger.info(f"accelerator.state:{accelerator.state}")

    # seed
    set_seed(seed=seed)
    # 加载模型、tokenizer
    model = ModelWrapper(model_dir)
    # for k,v in model.named_parameters():
    #     if ".jasper_mlp." in k:
    #         print(k)
    #     else:
    #         v.requires_grad=False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
    if conf["gradient_checkpointing"]:
        model.model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # 加载数据和teacher vector
    train_dataset = DistillationDataset_LMDB_RANDOM_ACCESS(file_path_list_or_dir=file_path_list_or_dir)
    # train_dataset = DistillationDataset_AUTO()
    train_dataloader = DataLoader(
        dataset=train_dataset,
        shuffle=shuffle_data,
        collate_fn=collate_fn_jasper_v2,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=True,
        # pin_memory=True,
        # pin_memory_device="cuda",
        prefetch_factor=2,
    )
    # 加载上次的训练状态
    accelerator.wait_for_everyone()
    # init log
    if "wandb" in log_init_kwargs:
        log_init_kwargs["wandb"]["dir"] = join(output_dir, "logs/wandb_logs")
        log_init_kwargs["wandb"]["config"] = {k: json.dumps(v, ensure_ascii=False) for k, v in conf.items()}
    accelerator.init_trackers(
        project_name=project_name,
        init_kwargs=log_init_kwargs
    )
    # Optimizer
    optimizer = AdamW(model.parameters(), lr=conf["learning_rate"], weight_decay=0.0)
    # scheduler
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / gradient_accumulation_steps)
    max_train_steps = num_update_steps_per_epoch * num_train_epochs
    if isinstance(conf["num_warmup_steps"], float):
        num_warmup_steps = int(max_train_steps * conf["num_warmup_steps"])
    else:
        num_warmup_steps = conf["num_warmup_steps"]
    lr_scheduler = get_scheduler(
        name=lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=max_train_steps,
        scheduler_specific_kwargs=scheduler_kwargs,

    )
    logger.debug(f"before prepare, len(train_dataloader): {len(train_dataloader)}")
    # prepare everything
    model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, lr_scheduler
    )
    logger.debug(f"after prepare, len(train_dataloader): {len(train_dataloader)}")
    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    ## PS: 多机多卡的问题，之前的计算没有考虑num_process,多机读卡下len(train_dataloader)会变小， 接下来的相当于是每张卡的数量
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / accelerator.gradient_accumulation_steps)
    max_train_steps = num_train_epochs * num_update_steps_per_epoch
    logger.debug(f"max_train_steps for each card:{max_train_steps}")
    starting_epoch, completed_steps = 0, 0
    progress_bar = tqdm(range(max_train_steps), disable=not accelerator.is_local_main_process)
    loss_value_dict = collections.defaultdict(list)

    if continue_train:
        logger.info(f"Continue train from {resume_model_dir}")
        accelerator.load_state(resume_model_dir)
        resume_step = int(os.path.basename(resume_model_dir).replace("step_", ""))
        completed_steps = resume_step
        starting_epoch = resume_step // num_update_steps_per_epoch
        resume_step -= starting_epoch * num_update_steps_per_epoch
    progress_bar.update(completed_steps)

    for epoch in range(starting_epoch, num_train_epochs):
        model.train()
        # skip new `skip_first_batches` to skip the batches when resuming from ckpt
        if continue_train and epoch == starting_epoch:
            # We need to skip steps until we reach the resumed step
            active_dataloader = accelerator.skip_first_batches(
                train_dataloader,
                resume_step * gradient_accumulation_steps
            )
        else:
            # After the first iteration though, we need to go back to the original dataloader
            active_dataloader = train_dataloader
        logger.debug(f"len(active_dataloader): {len(active_dataloader)}")

        for batch in active_dataloader:
            # print(batch["input_ids"].shape)
            with accelerator.accumulate(model):
                teacher_vectors = batch.pop("teacher_vectors")
                student_vectors = model(batch)

                batch_seq_len = int(batch["input_ids"].shape[1])
                # cosine loss

                cosine_loss = torch.tensor(0.0, device=accelerator.device)
                sim_loss = torch.tensor(0.0, device=accelerator.device)
                rank_loss = torch.tensor(0.0, device=accelerator.device)
                cosent_loss = torch.tensor(0.0, device=accelerator.device)

                # 计算cosine loss
                if "cos" in used_loss:
                    cos_teacher_vectors = F.normalize(teacher_vectors, p=2, dim=-1)
                    cos_stu_vecs = student_vectors
                    cosine_loss = (1 - (cos_stu_vecs * cos_teacher_vectors).sum() / len(cos_stu_vecs)) * 10
                    loss_value_dict["cosine_loss"].append(cosine_loss.item())

                # 计算similarity values
                if "sim" in used_loss:
                    target = torch.matmul(teacher_vectors, teacher_vectors.T)
                    sim_loss = F.mse_loss(
                        input=torch.matmul(cos_stu_vecs, cos_stu_vecs.T),
                        target=target,
                    ) * 100
                    loss_value_dict["sim_loss"].append(sim_loss.item())
                if "rank" in used_loss:
                    rank_label = torch.where(get_score_diff(teacher_vectors) < 0, 1, -1)
                    rank_loss = F.relu(get_score_diff(student_vectors) * rank_label + 0.05).mean() * 30
                    loss_value_dict["rank_loss"].append(rank_loss.item())
                if "cosent" in used_loss:
                    sim_label = torch.where(get_score_diff(teacher_vectors) < 0, 1, -1)
                    score_diff = get_score_diff(student_vectors)
                    cosent_loss = torch.logsumexp(
                        torch.cat([100.0 * score_diff * sim_label, torch.zeros(1, device=score_diff.device)]),
                        dim=0
                    ) / 40.0
                    loss_value_dict["cosent_loss"].append(cosent_loss.item())

                loss = sim_loss + cosine_loss + rank_loss + cosent_loss

                accelerator.backward(loss)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                if accelerator.sync_gradients:
                    ##########################  debug 信息  #######################################################
                    if accelerator.is_main_process and (
                            completed_steps == 5 or random.random() < print_debug_info_prob):
                        input_ids = batch["input_ids"].cpu().numpy()
                        attention_mask = batch["attention_mask"].cpu().numpy()
                        debug_index = random.randint(0, len(input_ids) - 1)

                        logger.debug(f"input_ids.shape: {input_ids.shape}")
                        logger.debug(f"attention_mask.shape: {attention_mask.shape}")

                        logger.debug(f"debug_index: {debug_index}")
                        logger.debug(f"input_ids: {input_ids[debug_index].tolist()[:]}")
                        logger.debug(f"input_tokens: {tokenizer.decode(input_ids[debug_index][:])}")
                        logger.debug(f"attention_mask: {attention_mask[debug_index].tolist()}")
                        logger.debug(f"teacher_vectors shape: {teacher_vectors.shape}")
                        logger.debug(f"teacher_vectors[:5,:5]: {teacher_vectors[:5, :5]}")
                    ###############################################################################################
                    # if completed_steps > 15:
                    #     print("completed_steps", completed_steps, batch["input_ids"].cpu().numpy()[0][:10])
                    # print(max_length)
                    progress_bar.update(1)
                    completed_steps += 1
                    if completed_steps == 15:
                        save_model()
                    if completed_steps % save_steps == 0 and completed_steps > 0:
                        save_model()
                    # log
                    if accelerator.is_main_process:
                        # print("loss_value_dict[cosine_loss]", len(loss_value_dict["cosine_loss"]))
                        if loss_value_dict["cosine_loss"]:
                            cos_value = sum(loss_value_dict["cosine_loss"]) / len(
                                loss_value_dict["cosine_loss"])
                        else:
                            cos_value = 0.0

                        if loss_value_dict["sim_loss"]:
                            sim_value = sum(loss_value_dict["sim_loss"]) / len(
                                loss_value_dict["sim_loss"])
                        else:
                            sim_value = 0.0
                        if loss_value_dict["rank_loss"]:
                            rank_value = sum(loss_value_dict["rank_loss"]) / len(
                                loss_value_dict["rank_loss"])
                        else:
                            rank_value = 0.0

                        if loss_value_dict["cosent_loss"]:
                            cosent_value = sum(loss_value_dict["cosent_loss"]) / len(
                                loss_value_dict["cosent_loss"])
                        else:
                            cosent_value = 0.0

                        curr_lr = float(lr_scheduler.get_last_lr()[-1])
                        logger.info(
                            f"epoch-{epoch},completed_steps-{completed_steps},lr:{curr_lr},cosine_loss:{cos_value},sim_loss:{sim_value},rank_loss:{rank_value},cosent_loss:{cosent_value},batch_seq_len:{batch_seq_len}"
                        )

                        accelerator.log(
                            {
                                "cosine_loss": cos_value,
                                "sim_loss": sim_value,
                                "rank_loss": rank_value,
                                "cosent_loss": cosent_value,
                                # "batch_seq_len": batch_seq_len,
                                "lr": curr_lr
                            },
                            step=completed_steps
                        )
                        loss_value_dict["cosine_loss"] = []
                        loss_value_dict["sim_loss"] = []
                        loss_value_dict["rank_loss"] = []
                        loss_value_dict["cosent_loss"] = []

        save_model()
    accelerator.end_training()
