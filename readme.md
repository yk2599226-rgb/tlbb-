# 天龙八部 RAG

equb 国际通用电子书格式

> 运行前将 `.env.example` 复制为 `.env` 并填写配置；`天龙八部.epub` 因版权原因未入库，请自行准备放在项目根目录。

RAG设计思路：切片之前先得找这种为文件格式相对应的loader，然后用loader加载文件，最后用切片器切片。

我们学习了loader（文档加载器），splitter（切片器），milvus（向量数据库），RAG 流程完全跑通了
- loader 从各种来源加载文档
epub 网络小说的标准格式 相应的加载器
- splitter 文档切片器
separator 切割符号 。 ！ ？ 
chunk_size 每个切片的大小
overlap 每个切片之间的重叠大小
- embedding 文档向量化 
1024 维度 百万字
- milvus 数据库
- rag 流程
cosine top_k 
