// dotnet run -- model.atse "Why is the sky blue?"
using AtseEngine;

using var model = new Model(args[0]);
using var answer = model.Send(new
{
    messages = new[] { new { role = "user", content = args.Length > 1 ? args[1] : "Why is the sky blue?" } },
    max_tokens = 500,
    thinking = false,
});
await foreach (var piece in answer)
    if (!piece.Thinking) Console.Write(piece.Text);
Console.WriteLine($"\n{answer.Result}");
