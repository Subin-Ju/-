# 🤖간단한 미니 챗봇🤖
> 학습 데이터를 활용해 간단한 챗봇을 만들어 보았습니다:)


### 챗봇 실행 결과
![수행결과 이미지](chatbot_image/004.png)
![수행결과 이미지](chatbot_image/001.png)
![수행결과 이미지](chatbot_image/002.png)
![수행결과 이미지](chatbot_image/003.png)

<br><br>

## 활용한 파일
> 출처 : https://raw.githubusercontent.com/songys/Chatbot_data/refs/heads/master/ChatbotData.csv

<br>

## 데이터 전처리
### 토커나이저 학습
**Sentence Piece 활용**  
```
import sentencepiece as spt  
input = 'QnA.txt'  
vocab_size = 10000  
model_prefix = 'QnA_chatbot'  
cmd = f'--input={input} --model_prefix={model_prefix} --vocab_size={vocab_size}'  
spt.SentencePieceTrainer.Train(cmd)
```

=> 여기서 생성한 `QnA_chatbot.vocab` 파일을 활용해 추후 한글 임베딩 진행

<br>

### 토큰화
```
VOCAB_SIZE = 15000  
from tensorflow.keras.preprocessing.text import Tokenizer  
Q_tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token='<oov>', filters='')  
Q_tokenizer.fit_on_texts(Q_inputs)  
Q_inputs_seq = Q_tokenizer.texts_to_sequences(Q_inputs)
```

💡 `VOCAB_SIZE = 15000`으로 해야 함!  
=> `QnA_chatbot.vocab` 파일을 확인한 결과, 10001개의 셀 확인.  
=> `Q.embedding_matrix.shape`을 찍어보면, 나중에 임베딩 matrix가 (14261, 100)으로 나오는 것 확인 가능  
⚠️ 이걸 잘못 설정했더니, 나중에 Q와 A가 이상하게 매칭되어서 인코딩-디코딩이 제대로 되었음에도 불구하고 이상한 추론 답변을 내놓음!!  
∴ VOCAB_SIZE를 설정할 때는, 넉넉하게 5000 정도 여유를 두자  

<br>

## 간단한 챗봇 구현🤖
```
def preprocess(text):
    # 학습 때 적용한 전처리와 동일하게!
    return text.lower().strip()

while True:
    user_input = input("질문: ")
    if user_input.strip() == '종료':
        print('챗봇을 종료합니다🤖')
        break

    # 1. 입력 전처리
    user_input_proc = preprocess(user_input)

    # 2. 토크나이저와 패딩
    seq = Q_tokenizer.texts_to_sequences([user_input_proc])
    seq_padded = pad_sequences(seq, maxlen=Q_max_len, padding='pre')

    # 3. 추론
    response = translate(seq_padded)

    # 4. 응답 출력
    print("답변:", response)
```
- 전처리를 해주지 않으니, `Q_inputs` 안에 있는 질문을 그대로 입력해도 올바른 답변이 출력되지 않는 경우 발생
