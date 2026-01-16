# 简介

IFEval 和 Gsm8k_cot 数据集测评工具， 安装方式：

首先确保Python=3.12环境

```
conda create -n lmeval python=3.12

git clone https://gitee.com/langcode_sz/lm-evaluation-harness.git

cd ./lm-evaluation-harness &&  pip install --resume-retries 3 .

pip install --resume-retries 3 torch==2.5.1

pip install langdetect immutabledict

```

测试方式：

```
# 评估ifeval数据集
lm-eval --predictions_file $IFEVAL_GENERATIONS_PATH \
  --tasks ifeval \
  --output_path $OUTPUT_PATH 

# 评估gsm8k_cot数据集
lm-eval --predictions_file $GSM8K_COT_GENERATIONS_PATH \
  --tasks gsm8k_cot  \
  --output_path $OUTPUT_PATH 

```

IFEVAL_GENERATIONS_PATH 和 GSM8K_COT_GENERATIONS_PATH 为模型推理后文件路径

OUTPUT_PATH 为结果输出目录