
DISTILL LAYERS


student_inter_dim: int = 24576:

Layer 1 
```
Layer 1  student_inter_dim: int = 32768:

[ 76.0s] Step 751/1500 | Loss: 0.36747 | Cosine Sim: 0.8435
[ 76.0s] Step 752/1500 | Loss: 0.37836 | Cosine Sim: 0.8404
[ 76.0s] Step 753/1500 | Loss: 0.25082 | Cosine Sim: 0.8947
[ 76.0s] Step 754/1500 | Loss: 0.23898 | Cosine Sim: 0.8938
[ 76.1s] Step 755/1500 | Loss: 0.25512 | Cosine Sim: 0.8963
[ 76.1s] Step 756/1500 | Loss: 0.27059 | Cosine Sim: 0.8837
[ 76.1s] Step 757/1500 | Loss: 0.22853 | Cosine Sim: 0.9014
[ 76.1s] Step 758/1500 | Loss: 0.26468 | Cosine Sim: 0.8798
[ 76.1s] Step 759/1500 | Loss: 0.26056 | Cosine Sim: 0.8898
[ 76.2s] Step 760/1500 | Loss: 0.24879 | Cosine Sim: 0.8899
[ 76.2s] Step 761/1500 | Loss: 0.26189 | Cosine Sim: 0.8826
[ 76.2s] Step 762/1500 | Loss: 0.26208 | Cosine Sim: 0.8922
[ 76.2s] Step 763/1500 | Loss: 0.26936 | Cosine Sim: 0.8888
[ 76.2s] Step 764/1500 | Loss: 0.26945 | Cosine Sim: 0.8770
[ 76.3s] Step 765/1500 | Loss: 0.28132 | Cosine Sim: 0.8769
[ 76.3s] Step 766/1500 | Loss: 0.25934 | Cosine Sim: 0.8901
[ 76.3s] Step 767/1500 | Loss: 0.25604 | Cosine Sim: 0.8904
[ 76.3s] Step 768/1500 | Loss: 0.26476 | Cosine Sim: 0.8876

```
student_inter_dim: int = 32768:
```
[Layer 01 | 50.2s] Step 500/2500 | Loss: 0.2009 | CosSim: 0.9119
[Layer 01 | 88.3s] Step 1000/2500 | Loss: 0.1921 | CosSim: 0.9187
[Layer 01 | 126.6s] Step 1500/2500 | Loss: 0.2642 | CosSim: 0.8901
[Layer 01 | 164.9s] Step 2000/2500 | Loss: 0.2801 | CosSim: 0.8771
[Layer 01 | 203.3s] Step 2500/2500 | Loss: 0.2859 | CosSim: 0.8870
[Layer 02 | 48.1s] Step 500/2500 | Loss: 0.1029 | CosSim: 0.9679
[Layer 02 | 86.9s] Step 1000/2500 | Loss: 0.1002 | CosSim: 0.9721
[Layer 02 | 125.8s] Step 1500/2500 | Loss: 0.1470 | CosSim: 0.9560
[Layer 02 | 164.8s] Step 2000/2500 | Loss: 0.1527 | CosSim: 0.9538
[Layer 02 | 203.9s] Step 2500/2500 | Loss: 0.1575 | CosSim: 0.9548
[Layer 03 | 47.8s] Step 500/2500 | Loss: 0.1657 | CosSim: 0.9378
[Layer 03 | 86.4s] Step 1000/2500 | Loss: 0.1479 | CosSim: 0.9473
[Layer 03 | 125.3s] Step 1500/2500 | Loss: 0.2620 | CosSim: 0.9059
[Layer 03 | 164.3s] Step 2000/2500 | Loss: 0.2538 | CosSim: 0.9054
[Layer 03 | 203.2s] Step 2500/2500 | Loss: 0.2609 | CosSim: 0.9120
```

STITCHING

```
{'loss': '353.4', 'grad_norm': '98.5', 'learning_rate': '7.5e-06', 'epoch': '0.005333'}

Step 60: 
{'loss': '92.77', 'grad_norm': '140', 'learning_rate': '4.917e-05', 'epoch': '0.032'}

{'loss': '172.8', 'grad_norm': '192', 'learning_rate': '9e-06', 'epoch': '0.008333'} 

{'loss': '137.6', 'grad_norm': '129', 'learning_rate': '1.9e-05', 'epoch': '0.01667'} 

{'loss': '100.6', 'grad_norm': '218', 'learning_rate': '2.9e-05', 'epoch': '0.025'}    

{'loss': '90.11', 'grad_norm': '44.75', 'learning_rate': '3.9e-05', 'epoch': '0.03333'}   

{'loss': '77.73', 'grad_norm': '29.38', 'learning_rate': '4.9e-05', 'epoch': '0.04167'}  

{'loss': '72.96', 'grad_norm': '23.38', 'learning_rate': '4.999e-05', 'epoch': '0.05'}       

{'loss': '66.75', 'grad_norm': '35.5', 'learning_rate': '4.997e-05', 'epoch': '005833'} 

{'loss': '64.65', 'grad_norm': '19.62', 'learning_rate': '4.992e-05', 'epoch': '0.06667'}

```



Retry from checkpoint-50

```
'loss': '63.86', 'grad_norm': '86.5', 'learning_rate': '4.75e-05', 'epoch': '0.008889'}      

{'loss': '63.52', 'grad_norm': '40.5', 'learning_rate': '4.748e-05', 'epoch': '0.01778'}     

{'loss': '62.43', 'grad_norm': '31.25', 'learning_rate': '4.745e-05', 'epoch': '0.02667'}     

{'loss': '62.72', 'grad_norm': '43.5', 'learning_rate': '4.739e-05', 'epoch': '0.03556'}    

{'loss': '61.24', 'grad_norm': '27.5', 'learning_rate': '4.732e-05', 'epoch': '0.04444'}   

{'loss': '60.48', 'grad_norm': '45.75', 'learning_rate': '4.723e-05', 'epoch': '0.05333'}  

{'loss': '61.2', 'grad_norm': '25.75', 'learning_rate': '4.712e-05', 'epoch': '0.06222'}  

{'loss': '61.26', 'grad_norm': '17.62', 'learning_rate': '4.699e-05', 'epoch': '0.07111'}   

{'loss': '60.77', 'grad_norm': '25', 'learning_rate': '4.684e-05', 'epoch': '0.08'}      

{'loss': '59.9', 'grad_norm': '26', 'learning_rate': '4.668e-05', 'epoch': '0.08889'}   

{'loss': '59.97', 'grad_norm': '30.12', 'learning_rate': '4.65e-05', 'epoch': '0.09778'}   

{'loss': '59.39', 'grad_norm': '19.88', 'learning_rate': '4.63e-05', 'epoch': '0.1067'}   

{'loss': '59.72', 'grad_norm': '27.5', 'learning_rate': '4.608e-05', 'epoch': '0.1156'}   

{'loss': '59.36', 'grad_norm': '36.75', 'learning_rate': '4.584e-05', 'epoch': '0.1244'}   

{'loss': '59.04', 'grad_norm': '45.75', 'learning_rate': '4.559e-05', 'epoch': '0.1333'}    

{'loss': '59.67', 'grad_norm': '27.38', 'learning_rate': '4.532e-05', 'epoch': '0.1422'}  

{'loss': '59.4', 'grad_norm': '32.5', 'learning_rate': '4.503e-05', 'epoch': '0.1511'}  

{'loss': '60.23', 'grad_norm': '51', 'learning_rate': '4.473e-05', 'epoch': '0.16'}      

{'loss': '60.49', 'grad_norm': '27.12', 'learning_rate': '4.441e-05', 'epoch': '0.1689'}    

{'loss': '59.1', 'grad_norm': '26.5', 'learning_rate': '4.407e-05', 'epoch': '0.1778'}   

{'loss': '58.91', 'grad_norm': '24.5', 'learning_rate': '4.372e-05', 'epoch': '0.1867'}   

{'loss': '59.02', 'grad_norm': '48.25', 'learning_rate': '4.335e-05', 'epoch': '0.1956'}  

{'loss': '57.71', 'grad_norm': '13.44', 'learning_rate': '4.296e-05', 'epoch': '0.2044'}   

{'loss': '57.74', 'grad_norm': '24.38', 'learning_rate': '4.257e-05', 'epoch': '0.2133'}     

{'loss': '58.24', 'grad_norm': '32.5', 'learning_rate': '4.215e-05', 'epoch': '0.2222'}  

{'loss': '57.88', 'grad_norm': '40.25', 'learning_rate': '4.172e-05', 'epoch': '0.2311'}     

{'loss': '58.1', 'grad_norm': '99', 'learning_rate': '4.128e-05', 'epoch': '0.24'}    

{'loss': '57.01', 'grad_norm': '34.5', 'learning_rate': '4.082e-05', 'epoch': '0.2489'}  

{'loss': '57.98', 'grad_norm': '35', 'learning_rate': '4.035e-05', 'epoch': '0.2578'}     

{'loss': '56.9', 'grad_norm': '30.25', 'learning_rate': '3.987e-05', 'epoch': '0.2667'}    

{'loss': '57.05', 'grad_norm': '24.75', 'learning_rate': '3.938e-05', 'epoch': '0.2756'}   

{'loss': '56.89', 'grad_norm': '40', 'learning_rate': '3.887e-05', 'epoch': '0.2844'}   

{'loss': '56.44', 'grad_norm': '39.5', 'learning_rate': '3.835e-05', 'epoch': '0.2933'}   

{'loss': '59.08', 'grad_norm': '79.5', 'learning_rate': '3.782e-05', 'epoch': '0.3022'}  

{'loss': '58.28', 'grad_norm': '81', 'learning_rate': '3.728e-05', 'epoch': '0.3111'}   

{'loss': '56.15', 'grad_norm': '42', 'learning_rate': '3.672e-05', 'epoch': '0.32'}
```



FIXING the loss function :

with 

```
class StandardSFTTrainer(SFTTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        loss = outputs.loss
        if num_items_in_batch is not None:
            loss = loss * (inputs["labels"] != -100).sum() / num_items_in_batch
        return (loss, outputs) if return_outputs else loss


```
```
{'loss': '7.376', 'grad_norm': '19.62', 'learning_rate': '0.00015', 'epoch': '0.01905'}   

{'loss': '7.628', 'grad_norm': '9.312', 'learning_rate': '0.0001497', 'epoch': '0.0381'}  

{'loss': '7.552', 'grad_norm': '7.719', 'learning_rate': '0.0001492', 'epoch': '0.05714'}   

{'loss': '7.208', 'grad_norm': '14.44', 'learning_rate': '0.0001484', 'epoch': '0.07619'}
```








