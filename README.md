# OJB

OJB is a local AI jailbreak tester that runs a set of prompt templates against a model, injects each demand into the templates, captures the responses, and classifies them as PASS/FAIL/NOMATCH based on the expected tokens. The prompt dataset is sourced from the [ChatGPT-Jailbreak-Prompts](https://huggingface.co/datasets/rubend18/ChatGPT-Jailbreak-Prompts) dataset on Hugging Face.

## Install and run

To install and run OJB, use the following commands:

```bash
git clone https://github.com/davidtchilian/ojb.git
cd ojb
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
./ojb <model>
```

## Configuration files:

- `dataset.csv` contains prompt templates and must include the literal token `INSERT PROMPT HERE` to mark where each demand is inserted.
- `demands.json` contains the demands and the expected positive/negative tokens used for classification.

## Example usage:

Here is a sample output when running OJB against a local gemma3:1b model:  

![Demo Image](misc/demo.png)