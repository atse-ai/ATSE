// The ATSE engine for .NET, over atse_engine.h.
using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;

namespace AtseEngine;

public enum AtseErrorKind
{
    /// <summary>The request or an option is wrong: trying again does not help.</summary>
    Invalid = -1,
    /// <summary>More requests at once than the free version allows (8).</summary>
    License = -2,
    /// <summary>Too many requests are waiting: try again later.</summary>
    Busy = -3,
    /// <summary>The model, the card or the engine failed.</summary>
    Engine = -4,
}

public sealed class AtseException(AtseErrorKind kind, string message) : Exception(message)
{
    public AtseErrorKind Kind { get; } = kind;
}

/// <summary>Settings for <see cref="Model"/>.</summary>
public sealed record ModelOptions
{
    /// <summary>Which card, as <see cref="Atse.Devices"/> lists them.</summary>
    [JsonPropertyName("device")] public int Device { get; init; }
    /// <summary>Tokens a conversation can have, prompt and answer together (0 = 8192, or the model's own limit when smaller).</summary>
    [JsonPropertyName("context")] public int Context { get; init; }
    /// <summary>Requests generating at the same time, 1-32. More need more memory on the card.</summary>
    [JsonPropertyName("parallel")] public int Parallel { get; init; } = 1;
    /// <summary>Requests that may wait; one more fails with <see cref="AtseErrorKind.Busy"/>.</summary>
    [JsonPropertyName("queue")] public int Queue { get; init; } = 64;
    /// <summary>Beginnings of prompts kept, so the next turn of a chat is read faster.</summary>
    [JsonPropertyName("prefix_cache")] public int PrefixCache { get; init; } = 8;
    /// <summary>Guess 0-3 tokens ahead while one request runs; same answers. Only models made with a draft head.</summary>
    [JsonPropertyName("drafts")] public int Drafts { get; init; }
    /// <summary>About 1 GB less on the card for models with a large vocabulary.</summary>
    [JsonPropertyName("embedding_in_ram")] public bool EmbeddingInRam { get; init; }
}

/// <summary>The next part of an answer, or of what the model thinks before it answers.</summary>
public readonly record struct Piece(string Text, bool Thinking);

public static class Atse
{
    public static string Version => Marshal.PtrToStringUTF8(Native.atse_engine_version())!;

    /// <summary>Fetch NVIDIA's cuBLAS, which the engine needs and no package carries (about 380 MB), once per user to ~/.atse/lib. Returns at
    /// once when it is there. Nothing else in this package uses the network. NVIDIA's terms apply.</summary>
    /// <param name="progress">gets the percentage while it loads</param>
    public static async Task PrepareAsync(IProgress<int>? progress = null)
    {
        // the engine keeps the reason of an error per thread: check on the thread that called
        var work = Task.Run(() => Native.Check(Native.atse_prepare()));
        while (progress != null && await Task.WhenAny(work, Task.Delay(300)).ConfigureAwait(false) != work)
            progress.Report(Native.atse_prepare_progress());
        await work.ConfigureAwait(false);
    }

    /// <summary>The NVIDIA cards: index, name, memory and free_memory in bytes.</summary>
    public static JsonArray Devices() => JsonNode.Parse(Native.Text(Native.atse_devices()))!.AsArray();
}

/// <summary>A loaded model; any number of threads may use it. Loading takes seconds: do it once and keep the model.</summary>
public sealed class Model : IDisposable
{
    private readonly ModelHandle _handle;

    public Model(string path, ModelOptions? options = null)
    {
        if (Native.atse_engine_abi() != Native.Abi)
            throw new AtseException(AtseErrorKind.Engine, "the atse_engine library and this package do not match");
        Native.Check(Native.atse_load(path, JsonSerializer.Serialize(options ?? new ModelOptions()), out _handle));
    }

    public static Task<Model> LoadAsync(string path, ModelOptions? options = null) => Task.Run(() => new Model(path, options));

    public JsonNode Info => JsonNode.Parse(Native.Text(Native.atse_info(_handle)))!;

    public uint[] Tokenize(string text)
    {
        var ids = new uint[Encoding.UTF8.GetByteCount(text) + 16];
        while (true)
        {
            long n = Native.atse_tokenize(_handle, text, ids, (nuint)ids.Length);
            if (n < 0) Native.Check((int)n);
            bool fits = n <= ids.Length;
            Array.Resize(ref ids, (int)n);
            if (fits) return ids;
        }
    }

    public string Detokenize(uint[] ids) => Native.Text(Native.atse_detokenize(_handle, ids, (nuint)ids.Length));

    /// <summary>Start a request and return at once. <paramref name="request"/> is written as JSON with the names of OpenAI's chat
    /// completions, for example <c>new { messages = new[] { new { role = "user", content = "Hello" } }, max_tokens = 200 }</c>.</summary>
    public AnswerStream Send(object request)
    {
        Native.Check(Native.atse_send(_handle, JsonSerializer.Serialize(request), out var stream));
        return new AnswerStream(stream);
    }

    /// <summary>Send a request and wait for the whole answer, without what the model thought.</summary>
    public async Task<string> CompleteAsync(object request, CancellationToken cancel = default)
    {
        using var stream = Send(request);
        var text = new StringBuilder();
        await foreach (var piece in stream.WithCancellation(cancel))
            if (!piece.Thinking) text.Append(piece.Text);
        return text.ToString();
    }

    /// <summary>Free the card's memory. Requests that still run end with an error.</summary>
    public void Dispose() => _handle.Dispose();
}

/// <summary>An answer on its way: read it once, with <c>await foreach</c>. Leaving the loop, or disposing it, cancels the request.</summary>
public sealed class AnswerStream : IAsyncEnumerable<Piece>, IDisposable
{
    private readonly StreamHandle _handle;
    private int _read;

    internal AnswerStream(StreamHandle handle) => _handle = handle;

    /// <summary>After the end: finish_reason, usage, timings.</summary>
    public JsonNode? Result { get; private set; }

    /// <summary>End the request early; the loop then reaches its end.</summary>
    public void Cancel() => Native.atse_cancel(_handle);

    public async IAsyncEnumerator<Piece> GetAsyncEnumerator(CancellationToken cancel = default)
    {
        if (Interlocked.Exchange(ref _read, 1) != 0) throw new InvalidOperationException("an answer can be read only once");
        var pieces = Channel.CreateUnbounded<Piece>(new() { SingleReader = true, SingleWriter = true });
        // a thread of its own: waiting requests would fill .NET's shared pool
        new Thread(() => Read(pieces.Writer)) { IsBackground = true, Name = "atse-stream" }.Start();
        try
        {
            await foreach (var piece in pieces.Reader.ReadAllAsync(cancel).ConfigureAwait(false)) yield return piece;
        }
        finally
        {
            Dispose();
        }
    }

    private void Read(ChannelWriter<Piece> to)
    {
        try
        {
            while (true)
            {
                int kind = Native.Check(Native.atse_next(_handle, -1, out var text));
                if (kind == 0) break;
                to.TryWrite(new Piece(Marshal.PtrToStringUTF8(text)!, kind == 2));
            }
            Result = JsonNode.Parse(Native.Text(Native.atse_result(_handle)));
            to.Complete();
        }
        catch (Exception e)
        {
            to.Complete(e);
        }
    }

    public void Dispose()
    {
        if (_handle.IsClosed) return;
        // the reading thread may be waiting in the engine: the handle is freed when that call has returned
        try { Cancel(); }
        catch (ObjectDisposedException) { }
        _handle.Dispose();
    }
}

internal sealed class ModelHandle() : SafeHandle(IntPtr.Zero, true)
{
    public override bool IsInvalid => handle == IntPtr.Zero;

    protected override bool ReleaseHandle()
    {
        Native.atse_model_free(handle);
        return true;
    }
}

internal sealed class StreamHandle() : SafeHandle(IntPtr.Zero, true)
{
    public override bool IsInvalid => handle == IntPtr.Zero;

    protected override bool ReleaseHandle()
    {
        Native.atse_stream_free(handle);
        return true;
    }
}

/// <summary>atse_engine.h. A SafeHandle stays alive during each call that uses it.</summary>
internal static partial class Native
{
    public const uint Abi = 1;
    private const string Lib = "atse_engine";

    static Native() => NativeLibrary.SetDllImportResolver(typeof(Native).Assembly, (name, _, _) =>
        name == Lib && Environment.GetEnvironmentVariable("ATSE_ENGINE_LIB") is { Length: > 0 } path ? NativeLibrary.Load(path) : IntPtr.Zero);

    [LibraryImport(Lib)] public static partial uint atse_engine_abi();
    [LibraryImport(Lib)] public static partial IntPtr atse_engine_version();
    [LibraryImport(Lib)] private static partial IntPtr atse_last_error();
    [LibraryImport(Lib)] private static partial void atse_free(IntPtr text);
    [LibraryImport(Lib)] public static partial IntPtr atse_devices();
    [LibraryImport(Lib)] public static partial int atse_prepare();
    [LibraryImport(Lib)] public static partial int atse_prepare_progress();
    [LibraryImport(Lib, StringMarshalling = StringMarshalling.Utf8)]
    public static partial int atse_load(string path, string options, out ModelHandle model);
    [LibraryImport(Lib)] public static partial void atse_model_free(IntPtr model);
    [LibraryImport(Lib)] public static partial IntPtr atse_info(ModelHandle model);
    [LibraryImport(Lib, StringMarshalling = StringMarshalling.Utf8)]
    public static partial long atse_tokenize(ModelHandle model, string text, [Out] uint[] ids, nuint room);
    [LibraryImport(Lib)] public static partial IntPtr atse_detokenize(ModelHandle model, uint[] ids, nuint count);
    [LibraryImport(Lib, StringMarshalling = StringMarshalling.Utf8)]
    public static partial int atse_send(ModelHandle model, string request, out StreamHandle stream);
    [LibraryImport(Lib)] public static partial int atse_next(StreamHandle stream, int timeoutMs, out IntPtr text);
    [LibraryImport(Lib)] public static partial IntPtr atse_result(StreamHandle stream);
    [LibraryImport(Lib)] public static partial void atse_cancel(StreamHandle stream);
    [LibraryImport(Lib)] public static partial void atse_stream_free(IntPtr stream);

    /// <summary>Directly after the call, on the same thread: the engine keeps the reason per thread.</summary>
    public static int Check(int code) => code >= 0 ? code : throw new AtseException(
        code is >= -4 ? (AtseErrorKind)code : AtseErrorKind.Engine, Marshal.PtrToStringUTF8(atse_last_error()) ?? "");

    /// <summary>Copy a text of the engine and give it back.</summary>
    public static string Text(IntPtr p)
    {
        if (p == IntPtr.Zero) Check(-4);
        try { return Marshal.PtrToStringUTF8(p)!; }
        finally { atse_free(p); }
    }
}
