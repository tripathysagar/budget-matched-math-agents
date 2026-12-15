# Budget-matched math agents

Experiments with Qwen3-0.6B on MATH-500 compare a baseline, five-sample
voting, self-critique, actor-critique and independent agreement.

See the [project and file guide](PROJECT_GUIDE.md) for a breakdown of every experiment and published file.

## Results

The final 500-question run scored 339/500 for the baseline and 342/500
for actor-critique, which used about 56% more tokens per question.
The paired comparison does not establish a reliable accuracy advantage.

## Running a pilot

Start an OpenAI-compatible vLLM endpoint and set OPENAI_BASE_URL to its
API base URL. Install the dependencies used by math500_method_sweep.py
in your Python environment, then run

```bash
python math500_method_sweep.py --rows 10 --output runs/pilot.jsonl
```

See [the sweep guide](MATH500_METHOD_SWEEP.md) for output formats and
[logs](logs/README.md) for the published run log and summary.
Raw prompts and completions are stored locally under runs/.

## License

MIT. See [LICENSE](LICENSE).
