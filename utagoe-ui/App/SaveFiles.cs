using Utagoe.Native;

namespace Utagoe.App;

internal static class SaveFiles
{
    public const int Default = 1, Aligned = 2, Raw = 4;

    public static int Effective(int kind, int mask)
    {
        if (kind == 1) return Aligned;
        if (kind != 0) return Default;
        int m = mask & 7;
        return m == 0 ? Default : m;
    }

    public static int Effective(in CoreSettings s) => Effective(s.OutputKind, s.SaveMask);

    public static int Kind(in CoreSettings s) => s.OutputKind == 0 && Effective(s) == Aligned ? 1 : s.OutputKind;

    public static List<string> Extras(string output, in CoreSettings s)
    {
        var files = new List<string>();
        if (Kind(s) != 0) return files;
        int m = Effective(s);
        string dir = Path.GetDirectoryName(output) ?? "";
        string stem = Path.GetFileNameWithoutExtension(output), ext = Path.GetExtension(output);
        string With(string suffix) => Path.Combine(dir, stem + suffix + ext);
        if ((m & Raw) != 0) files.Add(With("_raw"));
        if ((m & Aligned) != 0)
        {
            var (main, inst) = Core.AlignedPairPaths(output);
            files.Add(main);
            files.Add(inst);
        }
        return files;
    }
}
