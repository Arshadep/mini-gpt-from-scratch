# MiniGptModel From Scratch

Take a sentence and predict the next token built step by step using numpy.

## How it works
1. Tokenizer turns the  sentence to Token Ids
2. Each TokenId pick row from random embeding table
3. Attention each rows scores again every rows and softmax
4. feed forward : w1 then relu the w2
5. the last row  mutiple with w_out  gives scores for every token 
6. softmax turns scores to probablities
7. argmax pick the highest score thats the next TokenId
8. Tok.Decode tturns the tokenId to words 




