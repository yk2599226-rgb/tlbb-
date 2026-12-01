import 'dotenv/config';
import {
    // milvus客户端类 c/s 架构 就是client 和 server 之间的通信
    // B/S 架构 是浏览器和服务器之间的通信
    MilvusClient,
    // 相似度计算类型 有cosine 余弦相似度 有euclidean 欧氏距离度量
    MetricType,
}from '@zilliz/milvus2-sdk-node';
import {
    ChatOpenAI,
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
const model = new ChatOpenAI({
    temperature: 0.1,
    model: process.env.MODEL_NAME,
    apiKey: process.env.OPENAI_API_KEY,
    configuration:{
        baseURL: process.env.OPENAI_API_BASE_URL,
    },
})

// 函数名要有可读性，一个函数只干一个功能，一个函数只有一个返回值
// 检索相关内容
async function retrieveRelevantContent(question,k=3){
    try{
        const queryVector = await embeddings.embedQuery(question);//问题向量化
        const searchRes = await client.search({//更具向量查询
            collection_name: COLLECTION_NAME,
            vector: queryVector,
            limit: k,
            metric_type: MetricType.Cosine,
            output_fields:['id','book_id','chapter_num','index','content'],
        });
        return searchRes.results;
    }catch(err){
        console.error('查询失败 ', err.message);
        return [];
    }
}
// 回答图书问题
async function answerEbookQuestion(question,k=3){
    try{
        const retrievedContent = await retrieveRelevantContent(question,k);
        if (retrievedContent.length === 0){
            console.log('没有找到相关内容');
            return '抱歉，我没有找到相关的内容';
        }
        const context= retrievedContent.map((item,index) => `
        资料${index+1}
        章节：第 ${item.chapter_num} 章
        原文：${item.content}
        `).join('\n\n----\n\n');
        const prompt =`你是一个专业的《天龙八部》图书助手，根据用户的图书内容回答问题，用专业的语言。情根据以下图书内容回答问题
        ${context}
        问题:${question}
        回答要求：
        1.如果片段中有相关信息，请结合片段内容回答问题。。
        2.可以综合多个片段的内容提供完整的答案
        3.如果片段中没有相关信息，请温和告知用户。
        4.回答要准确，符合小说情节和人物设定
        5.可以引用原文内容来支持你的回答
        AI助手的回答:
               `;
        const response = await model.invoke(prompt);
        return response.content;
    }catch(err){
        console.error('查询失败 ', err.message);
    }
}
async function main(){
    try{
        await client.connectPromise;//连接数据库
        try{
            await client.loadCollection({//加载集合
                collection_name: COLLECTION_NAME,
            });
            console.log('加载集合成功');
        }catch(err){
            console.error('加载集合失败 ', err.message);
            return;
        }
        const result = await answerEbookQuestion('鸠摩智会什么武功',5);
        console.log(result);
    }catch(err){
        console.error('查询失败 ', err.message);
    }
}
main().catch(console.error);