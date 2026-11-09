# 上传GitHub

解压ZIP，进入MS-AGAT文件夹。将其中的文件及子目录上传至仓库根目录，使README.md直接显示在首页。也可在本目录执行以下命令，替换真实的空仓库地址：

```bash
git init
git add .
git status
git commit -m "Prepare MS-AGAT public release"
git branch -M main
git remote add origin https://github.com/YOUR_ACCOUNT/MS-AGAT.git
git push -u origin main
```

请由作者选择许可证，补充真实论文引用及仓库链接。不要上传数据集图像、检测缓存、权重、虚拟环境、临时测试依赖或原始ZIP。需要发布权重时可单独使用Release附件并附校验和。

本包尚未推送到远程仓库。原始说明归档在SUPPLIED_README.md；与当前入口冲突时以根目录README.md为准。
