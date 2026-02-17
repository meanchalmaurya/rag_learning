from model.LlmModelRetriever import LlmModel

if __name__ == "__main__":
    llmObj = LlmModel()
    answer = llmObj.createAnswer("what is aws bedrock")
    print('-----------------------------------RAG SYSTEM RESPONSE---------------------------------------------------------')
    print(answer[0].get('text'))