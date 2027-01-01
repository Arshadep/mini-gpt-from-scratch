from transformers import AutoTokenizer
import numpy as np
tok = AutoTokenizer.from_pretrained('gpt2')


string_encoded=tok.encode('dog bite man')

print('Encoded data',string_encoded)

embeding_table=np.round(np.random.randn(50257,4),2)
# rounded_table=np.round(embeding_table,2)

# print('rounded_table',rounded_table)

dog_row=embeding_table[string_encoded[0]]
bite_row=embeding_table[string_encoded[1]]
man_row=embeding_table[string_encoded[2]]
#below shows only the number of rows that youre asking 
w_q = np.random.randn(4,4)
w_k = np.random.randn(4,4)
w_v = np.random.randn(4,4)
w1 =np.random.randn(4,16)
w2 = np.random.randn(16,4)
W_out= np.random.randn(4,50257)
for step in range(10):

    rows_for_the_string=embeding_table[string_encoded]

    print('dogs_row',np.round(dog_row,2))
    print('bite_row',np.round(bite_gitrow,2))
    print('man_row',np.round(man_row,2))
    print ('sentence rows table\n',rows_for_the_string)
    flip_table=rows_for_the_string.T
    print('Flip Table\n',flip_table)


    q = rows_for_the_string @ w_q
    k = rows_for_the_string @ w_k
    v = rows_for_the_string @ w_v

    scores =q @ k.T
    print('scores',scores)

    scores = scores / np.sqrt(4) 
    print('scores New\n',scores)

    new_result_of_tblwith_flip = np.round(rows_for_the_string @ flip_table,2)
    # below do the exponential np.exp --> bigger number will be bigger and smaller will be neglegible
    # x_scored = np.round(np.exp(new_result_of_tblwith_flip),2)
    x_scored = np.round(np.exp(scores),2)
    #adding one row and sum it -->axis=1 mean row wise and axis=0 means colum wise
    rows_total_straight_line =x_scored.sum(axis=1)
    #below result shows as column
    rows_total =x_scored.sum(axis=1,keepdims=True)

    softmax_weight =x_scored / rows_total
    # updated_rows= softmax_weight @ rows_for_the_string
    updated_rows= softmax_weight @ v

    print('New result table after multiplying \n',new_result_of_tblwith_flip)
    print('exponential\n',x_scored)
    print('rows total straight \n',rows_total_straight_line)
    print('rows total as column\n',rows_total)
    print('softmax_weight\n',np.round(softmax_weight,2))

    print('Final updated rows\n',np.round(updated_rows,2))


    print('w1\n',w1)
    # 3,4  * 4,16
    h = updated_rows @ w1
    print('h value',h)
    print('h shape',h.shape)
    h_relu =np.maximum(0,h)

    print('h relu\n',np.round(h_relu,2))

    
    out_data = h_relu @ w2
    #h_relu is (3,16) and w2 is (16,4) both middle should match ie 16 then result is (3,4)
    print ('feed forward\n',out_data)
    #-1 means the last row
    man_data= out_data[-1]
    

    scores= man_data @ W_out

    print('scores_shape',scores.shape)

    exp_scores = np.exp(scores)
    #softmax
    probs = exp_scores / exp_scores.sum()
    next_id = np.argmax(probs)
    print(probs.sum()) 

    print('next_id',next_id) 
    print(tok.decode(next_id))
    if next_id == 50256:
        break
    
    string_encoded.append(next_id)


print('Final word',tok.decode(string_encoded))