import yaml
from model_factory import create_model
from pathlib import Path

# Shared test messages for all tests
TEST_MESSAGES = [
    [
        {"role": "system", "content": "Please answer the following questions using Chinese."},
        {"role": "user", "content": "What is the capital of France?"}
    ],
    [
        {"role": "user", "content": "What is 2+2?"}
    ]
]


def run_test(config_path: str, test_name: str):
    """
    Generic test function that runs the same tests for any model.

    Args:
        config_path: Path to the model configuration YAML file
        test_name: Name of the test (for display)
    """
    print("=" * 60)
    print(f"Testing: {test_name}")
    print("=" * 60)

    # Create model from config
    model_interface = create_model(config_path)

    # Generate responses
    print(f"\nGenerating {len(TEST_MESSAGES)} responses...")
    responses = model_interface.generate(TEST_MESSAGES)

    # Print results
    print("\n" + "-" * 60)
    print("Results:")
    print("-" * 60)
    for i, (messages, response) in enumerate(zip(TEST_MESSAGES, responses)):
        print(f"\n[Request {i+1}]")
        for msg in messages:
            role = msg['role'].capitalize()
            content = msg['content']
            print(f"  {role}: {content}")
        print(f"\n[Response {i+1}]")
        print(f"  {response}")
    print("\n" + "=" * 60 + "\n")


def test_openai_gpt4_1_mini():
    """Test OpenAI GPT-4.1-mini model."""
    config_path = "configs/openai/gpt-4.1-mini.yaml"
    run_test(config_path, "OpenAI GPT-4.1-mini")


def test_vllm_offline_qwen2_5b_instruct():
    """Test vLLM Offline with Qwen2.5-3B-Instruct model."""
    config_path = "configs/vllm_offline/Qwen2.5-3B-Instruct.yaml"
    run_test(config_path, "vLLM Offline - Qwen2.5-3B-Instruct")

def test_eeyore_sft_epoch2_dpo_round1_epoch1_llama3_1_8b():
    """Test vLLM Offline with Eeyore SFT model."""
    config_path = "configs/vllm_offline/eeyore_sft_epoch2_dpo_round1_epoch1_llama3.1_8B.yaml"
    run_test(config_path, "vLLM Offline - Eeyore SFT")

if __name__ == "__main__":
    # Uncomment the test you want to run

    test_openai_gpt4_1_mini()
    # test_vllm_offline_qwen2_5b_instruct()
    # test_eeyore_sft_epoch2_dpo_round1_epoch1_llama3_1_8b()