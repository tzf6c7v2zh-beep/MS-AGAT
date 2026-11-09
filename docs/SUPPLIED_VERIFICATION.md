# MS-AGAT 代码检查记录

## 已完成检查

1. 153/163类检测词表索引与附录B顺序核对。
2. 静态编译检查：Python源码正常编译。
3. 单元测试：7项检查通过，涵盖划分隔离、三分支边数、对比损失、模型前向与反向传播。
4. 采用小型模拟数据完成一个epoch训练、保存最佳权重及独立测试评估。
5. MIT-67、153类检测词表、默认配置下，模型注册参数量29,462,832。
6. 池化评分MLP参与正常前向计算及梯度更新，权重可正常保存和加载。

## 正式实验运行

完整MIT-67、SUN-397、LS-15数据集训练及论文成绩须在实际数据与模型权重具备时执行。当前交付包不附任何真实数据集成绩或训练完成的模型checkpoint。

## 检查命令

```bash
python -m unittest discover -s tests -v
python -m compileall -q msagat scripts tests
python scripts/count_parameters.py
```
