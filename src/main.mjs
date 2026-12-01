import 'dotenv/config';
import {
    parse
} from 'node:path';//path 解析路径
import{
    MilvusClient,
    DataType,
    MetricType,
    IndexType,

}from '@zilliz/milvus2-sdk-node';
import {
    OpenAIEmbeddings,
} from '@langchain/openai';
import{EPubLoader}from '@langchain/community/document_loaders/fs/epub';

import{
    RecursiveCharacterTextSplitter,
}from '@langchain/textsplitters';
//config
const COLLECTION_NAME = 'ebook';
const VECTOR_DIM = 1024;
const CHUNK_SIZE = 500;
const EPUB_FILE = './天龙八部.epub';
const ADDRESS= process.env.MILVUS_ADDRESS;
const TOKEN= process.env.MILVUS_TOKEN;
const BOOK_NAME = parse(EPUB_FILE).name;

//初始化embedding 模型
const embeddings = new OpenAIEmbeddings({
    apiKey: process.env.OPENAI_API_KEY,
    model:process.env.EMBEDDINGS_MODEL_NAME,
    configuration:{
        baseURL: process.env.OPENAI_API_BASE_URL,
    },
    dimension: VECTOR_DIM,//指定向量维度
});
//向量数据库的初始化
const client = new MilvusClient({
    address: ADDRESS,
    token: TOKEN,
});
// 确保集合已经存在
async function ensureCollection(bookID){
    //没有集合则建立，有就忽略
    try{
        // 判断是否已经创建集合
        const hasCollection = await client.hasCollection({
            collection_name: COLLECTION_NAME,
        });
        // console.log(hasCollection.value);
        // 如果集合不存在，就创建集合，创建索引，一套流程
        if (!hasCollection.value){
            console.log('集合不存在，开始创建');
            await client.createCollection({
                collection_name: COLLECTION_NAME,
                fields:[
                    {name:'id',data_type:DataType.VarChar,max_length:100,is_primary_key:true},
                    {name:'book_id',data_type:DataType.VarChar,max_length:100},
                    {name:'book_name',data_type:DataType.VarChar,max_length:200},
                    // 章节编号
                    {name:'chapter_num',data_type:DataType.Int32},
                    // 第几个数据切片
                    {name:'index',data_type:DataType.Int32},
                    {name:'content',data_type:DataType.VarChar,max_length:10000},
                    {name:'vector',data_type:DataType.FloatVector,dim:VECTOR_DIM},
                ]
            });
            console.log('集合创建成功');
            console.log('创建索引');
            await client.createIndex({
                collection_name: COLLECTION_NAME,
                field_name:'vector',
                // nlist 是k_mesns聚类 的参数，用于指定聚类的中心数量
                index_type: IndexType.IVF_FLAT,
                metric_type: MetricType.COSINE,
                params: {
                    nlist: 1024,//索引列表大小，把向量空间分成1024个筒子
                },
            });
            //cosine 高维相似度，不满，数据量大了
            console.log('索引创建成功');
        }
        // 后面是每次一定要做的，前面的if 已经确保了集合的存在，紧接着就是加载集合
        try{
            await client.loadCollection({//加载集合 加载集合是一定要做的
                collection_name: COLLECTION_NAME,
            });
            console.log('集合加载成功');
        }catch(err){
            console.error('集合已经处于加载状态');
        }
    }catch(err){
        console.error('创建集合时出错');
    }
}
// 加载并且处理epub文件
async function loadAndProcessEPubStreaming(bookId){
    try{
        console.log('开始加载epub文件', EPUB_FILE);
        const loader = new EPubLoader(EPUB_FILE,{
            //加载后按章节生成多个Document 内存需求的必然
            splitChapters:true,//按章节切割
        });
        const documents = await loader.load();
        console.log('加载完成，共加载', documents.length, '个文档');
        const textSplitter = new RecursiveCharacterTextSplitter({
            // 没有传入separator 就默认按空格切割
            chunkSize: CHUNK_SIZE,
            chunkOverlap: 50,//上下文重叠量 保持上下文连贯性
        });
        let totalInserted = 0;
        let documentLen = documents.length;//缓存优化，避免重复计算
        // 将每个章节的内容切割成多个数据切片 再插入数据库，这边模块化处理insertChunksBatch
        for(let chapterIndex = 0; chapterIndex < documentLen; chapterIndex++){
            // 拆分这一章的内容
            const chapter = documents[chapterIndex];
            const chapterContent = chapter.pageContent;
            console.log('正在拆分 第', chapterIndex+1, '/', documentLen);
            // 每个文档的内容都是一个字符串，需要切割成多个数据切片 再插入数据库，这边模块化处理insertChunksBatch
            const chunks = await textSplitter.splitText(chapterContent);
            console.log('拆分完成，共', chunks.length, '个数据切片');
            if (chunks.length === 0){
                console.log('跳过空章节');
                continue;
            }
            console.log('开始插入数据');
            const insertedCount = await insertChunksBatch(chunks,bookId,chapterIndex+1);
            totalInserted += insertedCount;
            console.log('已经插入', insertedCount, '条数据');
        }
        console.log(`共插入${totalInserted}条数据`);
        return totalInserted;
    }catch(err){
        console.error('加载epub文件时出错', err.message);
        throw err;
    }
}
// 批量插入数据 返回插入的数量是多少
async function insertChunksBatch(chunks,bookId,chapterNum){
    try{
        // 为空不需要插入
        if (chunks.length === 0){
            console.log('没有数据可插入');
            return 0;
        }
        // Promise.all 并发执行数组里的所有Promise，实现批量计算向量,然后组装数据到数组里
        const insertData = await Promise.all(
            chunks.map(async(chunk,chunkIndex)=>{
                const vector = await getEmbedding(chunk);
                return{
                    id: `${bookId}_${chapterNum}_${chunkIndex}`,
                    book_id: bookId,
                    book_name: BOOK_NAME,
                    chapter_num: chapterNum,
                    index: chunkIndex,
                    content: chunk,
                    vector: vector,
                }
            })
        )
        // 将组装好的data数据插入数据库
        const insertResult = await client.insert({
            collection_name: COLLECTION_NAME,
            data: insertData,
        });
        // 插入数量的条数 函数的返回结果要有可预测性 一致 Number确保数字类型
        return Number(insertResult.insert_cnt) || 0;
    }catch(err){
        console.error('批量插入数据时出错', err.message);
        throw err;
    }
}   
const main = async  ()=>{
    try{
        console.log("=".repeat(80));
        console.log('电子书处理程序');
        console.log("=".repeat(80));
        console.log('\n连接milvus 数据库...');
        await client.connectPromise;//先握手
        console.log('连接milvus server成功');
        const bookID=1;
        // 确保集合存在
        await ensureCollection(bookID);
        // 加载和处理epub文件 一遍切割 一遍embedding 一边存数据库
        await loadAndProcessEPubStreaming(bookID);

    }catch(err){
        console.error('确保集合时出错');
    }
    

}
main().catch(console.error);
