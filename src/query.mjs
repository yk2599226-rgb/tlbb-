import 'dotenv/config';
import {
    // milvus客户端类 c/s 架构 就是client 和 server 之间的通信
    // B/S 架构 是浏览器和服务器之间的通信
    MilvusClient,
    // 相似度计算类型 有cosine 余弦相似度 有euclidean 欧氏距离度量
    MetricType,
}from '@zilliz/milvus2-sdk-node';
import {
    OpenAIEmbeddings,
} from '@langchain/openai';
const ADDRESS= process.env.MILVUS_ADDRESS;
// api key
const TOKEN= process.env.MILVUS_TOKEN;
const COLLECTION_NAME = 'ebook';
// 向量维度
const VECTOR_DIM = 1024;
const embeddings = new OpenAIEmbeddings({
    apiKey: process.env.OPENAI_API_KEY,
    model:process.env.EMBEDDINGS_MODEL_NAME,
    // 模型参数
    configuration:{
        baseURL: process.env.OPENAI_API_BASE_URL,
    },
    // 向量维度
    dimension: VECTOR_DIM,
});
const client = new MilvusClient({
    address: ADDRESS,
    token: TOKEN,
});

async function main() {
    try{
        console.log('开始查询');
        await client.connectPromise;//先握手连接milvus数据库
        console.log('连接milvus server成功');
        await client.loadCollection({//加载集合
            collection_name: COLLECTION_NAME,
        });
        const query = '段誉的背景是什么？';
        const queryVector = await embeddings.embedQuery(query);//问题向量化
        const searchRes = await client.search({//更具向量查询
            collection_name: COLLECTION_NAME,
            vector: queryVector,
            limit: 3,
            metric_type: MetricType.Cosine,
            output_fields: ['id','book_id','book_name','chapter_num','index','content'],
        });
        searchRes.results.forEach((item,index)=>{
            console.log(`
                ${index+1}.[Score: ${item.score.toFixed(4)}]
                ID: ${item.id} \n
                书名: ${item.book_name} \n
                章节: ${item.chapter_num} \n
                索引: ${item.index} \n
                内容: ${item.content}
                `);
        })
           }catch(err){
        console.error('查询时出错', err.message);
        throw err;
    }
}
main()
.catch(err=>{
    console.error('查询时出错', err.message);
    throw err;
})
