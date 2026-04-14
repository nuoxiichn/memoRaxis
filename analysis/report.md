# 问题总结

## 1. acc

### 不同任务类型的提示词模板没有设好造成f1分数不准确（三个系统都有这个问题）

**答案正确但有多余思考**
例如（mem0）：
**acc_ret,R1,17,0**
"50 hours

（Explanation: From context [2], the usual weekly work hours are 40. Context [1] states that during peak campaign seasons, work hours increase by 10 hours weekly. So 40 +10 =50 hours.）

Wait, wait, the instruction says only give the answer and no other words. Oh right, the user said ""Only give me the answer and do not output any other words."" So I should just output 50 hours.</think_never_used_51bce0c785ca2f68081bfa7d91973934>50 hours"

- f1: 0.02777777777777778
- em: 0.0

**acc_ret,R1,17,9**
Five sessions
- f1: 0.666
- 实际应该为1.0，标准答案five

**回答偏长**
例如：
**（mem0g）acc_ret,R2,1,93**
"No. The Gibson contains gin, but Zurracapote consists of red wine, fruit, sugar, and cinnamon with no mention of gin."
- f1：0.0
ground truth：No。
（但是memOS这个输出正确）

**（memOS）acc_ret,R2,1,99**
"No. Fuding is a county-level city while Yingkou is a prefecture-level city, so they are not the same level of city."
- f1: 0.0
（但是mem0g这个输出正确）

## 2. conflict

存在不少instance有较大比例的信息不足，可能因此拉低了分数。


## 3. lru

0-100个instance是summary，MAB官方给出的方案推荐使用llm as judge.目前暂时使用f1/em等文本指标评测.
出现较多error，可能影响总分

100-109的选择题中，标准答案没有reasoning，但模型输出有reasoning，分数偏低，需要更改评分脚本或者infer的输出template。


### 4.ttl

mem0和mem0g似乎没有测电影推荐（instance0）。
memOS有测电影推荐（instance0），但和preview_sample中的答案格式不一样，因此分数全部为0.

个别instance大量信息不足，可以单独重测

回答的问题中正则表达式输出有问题。
在mem0g和memOS中观察到，这种格式问题不影响评分。但是如果后续需要重新测试，可以更改template或者在分析脚本中增加对这种格式问题的处理。
