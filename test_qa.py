from deepseek_vl_qa import DeepSeekVLQA
qa = DeepSeekVLQA()
qa.set_image("./image.png")

response1 = qa.ask("Describe the scene...")
response2 = qa.ask("What is the safest driving action?")

print("Scene Description:\n", response1)
print("\nRecommended Action:\n", response2)
qa.close()