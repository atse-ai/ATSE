// node examples/chat.js model.atse "Why is the sky blue?"
import { Model } from '../index.js'

const [path, question = 'Why is the sky blue?'] = process.argv.slice(2)
const model = await Model.load(path)
const answer = model.send({ messages: [{ role: 'user', content: question }], max_tokens: 500, thinking: false })
for await (const piece of answer) if (piece.type === 'text') process.stdout.write(piece.text)
console.log('\n', answer.result)
model.close()
