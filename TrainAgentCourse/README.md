# TrainAgentCourse

[Hugging Face Training Agents Course](https://huggingface.co/learn/training-agents-course/unit0/introduction) 用编程任务演示如何评估和训练 Agent。先在 MBPP 测试集上测基线，再收集教师模型的解题轨迹做监督微调（SFT），最后用同一套评估脚本比较训练前后的表现。

见 [实验报告](reports/sft_exp.md)，其中记录了 Unit 1 的 MBPP 基线、Unit 2 两组教师轨迹、训练参数和微调前后的对照结果。

## 脚本与官方教程

| 单元 | 本地脚本与练习 | Hugging Face 对应章节 |
| --- | --- | --- |
| 1 | [evaluate.py](unit1/evaluate.py) 测量编程任务基线 | [基线评估实操](https://huggingface.co/learn/training-agents-course/unit1/hands-on) |
| 1 | [evaluate_retention.py](unit1/evaluate_retention.py) 用 GSM8K 检查训练后数学能力是否下降 | [评估未参与训练的能力](https://huggingface.co/learn/training-agents-course/unit1/evaluating-agents#measure-what-you-didnt-train-on) |
| 2 | [genreate_traces.py](unit2/genreate_traces.py) 通过 vLLM 在本地运行教师模型 | [教师模型如何生成轨迹](https://huggingface.co/learn/training-agents-course/unit2/learning-from-traces#a-teacher-model-writes-the-traces) · [实操](https://huggingface.co/learn/training-agents-course/unit2/hands-on) |
| 2 | [generate_traces_openai.py](unit2/generate_traces_openai.py) 通过远程教师模型采集轨迹，属于本仓库扩展 | [轨迹数据格式](https://huggingface.co/learn/training-agents-course/unit2/trace-datasets) · [轨迹筛选](https://huggingface.co/learn/training-agents-course/unit2/advanced) |
| 2 | [train_sft.py](unit2/train_sft.py) 用轨迹微调学生模型 | [SFT 实操](https://huggingface.co/learn/training-agents-course/unit2/hands-on) · [只对助手回合计算损失](https://huggingface.co/learn/training-agents-course/unit2/completion-only-loss) |
| 2 | 再次运行 [evaluate.py](unit1/evaluate.py)，比较基座模型与微调模型 | [与基线对比](https://huggingface.co/learn/training-agents-course/unit2/evaluate) |

官方示例使用 `scripts/unit2/generate_traces.py`。本仓库对应的文件名是 `unit2/genreate_traces.py`，OpenAI 版本也从这个模块导入题目加载、工具定义和格式转换函数。

## 本地运行

在 `TrainAgentCourse/` 下使用已安装 [requirements.txt](requirements.txt) 的 Python 3.12 环境。下面的命令依次执行，第二步和第三步分别填入上一步打印的实际文件名和模型目录名。

```bash
source .venv/bin/activate
python unit2/genreate_traces.py --teacher Qwen/Qwen3-32B --num-problems 2 --samples-per-problem 1
python unit2/train_sft.py --dataset "outputs/unit2/<轨迹文件名>.jsonl" --epochs 1
python unit1/evaluate.py --models Qwen/Qwen3-1.7B "outputs/unit2/<模型目录名>" --tokenizer Qwen/Qwen3-1.7B --num-problems 2
```

第一步也可以用 `python unit2/generate_traces_openai.py --teacher <模型名> --num-problems 2 --samples-per-problem 1`，需要配置 `OPENAI_API_KEY`。只有通过测试的轨迹会写入训练文件，样本太少时文件可能为空。

- 评估结果保存在 `outputs/unit1/`，轨迹和模型保存在 `outputs/unit2/`。共享的 `outputs/logs/` 用单元名区分 vLLM 日志和训练指标。文件名包含时间戳和模型名，多模型评估用 `_vs_` 连接模型名。完整模型路径可在评估 JSON 中查看。
- 本地 vLLM 和 OpenEnv 默认使用 8000 和 8001 端口。使用相同端口的脚本请依次运行。
- 上面的训练命令保存完整模型。`--lora` 保存适配器，评估前需要与基座合并或使用支持 LoRA 的推理配置。
- 本地运行无需 HF Jobs。模型路径可以指向本地目录，未缓存的模型和 MBPP、GSM8K 数据集首次使用时仍需下载。默认不上传轨迹或模型。

## OpenAI 版如何收集一条轨迹

1. **取题。** `collect()` 从 MBPP 的 `train` 和 `validation` 取题。每题默认独立尝试 4 次，最多并发 4 个任务。
2. **让教师模型试写代码。** `run_one()` 在独立的 Python 会话中提供题目和第一条示例测试。模型调用 `run_python` 后，脚本把执行结果发回模型，它可以据此修改代码。每次尝试最多 6 轮。
3. **运行测试。** 脚本在同一会话中执行题目的准备代码和全部测试。得分为通过的测试数除以测试总数。
4. **写入样本。** `to_sft_row()` 默认只保留满分轨迹，整理工具参数并脱敏。每行 JSON 包含 `task_id`、`messages` 和 `tools`。启用 `--first-turn-only` 时会跳过满分筛选，仅保留题目和助手首轮回复，供对照实验使用。

默认的 `--auth-mode api` 通过 `OPENAI_API_KEY` 调用 Chat Completions。`--auth-mode codex` 复用已有的 Codex 登录，通过流式 Responses 接口收取结果。该接口可能随订阅服务更新。两种模式都需要运行代码的环境，默认在本地启动，也可用 `--env-url` 指向已有服务。

两个采集脚本默认都将轨迹写入 `outputs/unit2/<脚本名>_<时间戳>_<教师模型名>_traces.jsonl`。OpenAI 版保留 `generate_traces_openai` 前缀，指定 `--output` 时会用传入路径的文件名替换 `traces.jsonl`。可将完整文件路径直接传给 `train_sft.py --dataset`。
