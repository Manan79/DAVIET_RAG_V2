
from litellm import Router 
import os
from dotenv import load_dotenv

load_dotenv()

router = Router(
  model_list=[
    {
      "model_name": "gpt-6-luna",
      "litellm_params": {
        "model": "openrouter/gpt-6-luna",
        "api_base": "https://openrouter.ai/api/v1",
        "api_key": os.environ["OPENROUTER_API_KEY"],
        "rpm": 6
      }
    },
    {
      "model_name": "gpt-6.1-sol",
      "litellm_params": {
        "model": "openrouter/gpt-6.1-sol",
        "api_base": "https://openrouter.ai/api/v1",
        "api_key": os.environ["OPENROUTER_API_KEY"],
        "rpm": 6
      }
    }
  ],
  
#   fallbacks=[{"gpt-6-luna": ["gpt-6.1-sol"]}] # KEY CHANGE
)

response = router.completion(
  model="gpt-6.1-sol",
  messages=[{"role": "user", "content": "Hey, how's it going?"}],
)

print(response.choices[0].message.content)