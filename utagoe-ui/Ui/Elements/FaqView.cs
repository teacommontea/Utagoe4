using Utagoe.App;

namespace Utagoe.Ui;

internal sealed class FaqView : Panel
{
    private sealed record Link(string Text, string Url, string Detail = "");
    private sealed record Question(Func<string> Ask, Func<string> Answer, Link[] Links, Func<(string Text, Link Link)>? Note);

    private static readonly Link Unwa = new("Unwa - Big Beta 5e (Mel-RoFormer)", "https://huggingface.co/pcunwa/Mel-Band-Roformer-big/tree/main");

    private static readonly Question[] Questions =
    {
        new(() => L.T("I processed my audio already, but it didn't make the acapella clean."),
            () => L.T("Subtraction only removes what the two files share exactly. Official instrumentals are mastered on their own, without the vocal. The mastering limiter reacts to everything it hears, so with the vocal in the song it turns the music down a little more, and a little differently, on every loud hit. The instrumental never had that, so no subtraction can remove it. It stays in the acapella, usually as a crunch or thump on the kick drum in the loudest parts. Utagoe reduces what it can measure, but a cleaner trained on this kind of leftover can tidy up the result afterwards:"),
            new[]
            {
                new Link("Gillian - CleanInvert (BS-RoFormer)", "https://huggingface.co/gilliaan/Stem-Separation-Models/tree/main/CleanInvert/BandSplitRoformer"),
                new Link("Becruily - Invert Clean (Mel-RoFormer)", "https://huggingface.co/becruily/invert-clean/tree/main"),
            },
            () => (L.F("Becruily recommends pre-processing with {0}.", Unwa.Text), Unwa)),
        new(() => L.T("Where can I learn more, or find other tools for separating songs?"),
            () => L.T("Utagoe is one tool among many. Ultimate Vocal Remover (UVR) is a free app that runs separation models, including the cleaners above. deton24's guide is the community's big reference for separating instrumentals, vocals and other stems, and for mixing and mastering the results:"),
            new[]
            {
                new Link("Anjok07 & aufr33 - Ultimate Vocal Remover (UVR)", "https://github.com/anjok07/ultimatevocalremovergui",
                         "Discord: Anjok07 (.anjok, 770528998484082689), aufr33 (767947337078800404)"),
                new Link("deton24 - Instrumental, vocal & other stems separation & mix/master guide",
                         "https://docs.google.com/document/d/17fjNvJzj8ZGSer7c7OFe_CNfUKbAxEh_OBv94ZdRG5c",
                         "Discord: deton24 (408356309310636053)"),
            },
            null),
    };

    private static (Func<string> Heading, Func<string>[] Topics)[] Sections => new (Func<string>, Func<string>[])[]
    {
        (() => Messages.FaqAlgorithms, new Func<string>[]
        {
            () => Messages.Tips.Method, () => Messages.Tips.Model, () => Messages.Tips.FreqModel, () => Messages.Tips.Align,
            () => Messages.Tips.Fft,
        }),
        (() => Messages.FaqPreparing, new Func<string>[]
        {
            () => Messages.Tips.MatchBandwidth, () => Messages.Tips.MatchLowEnd, () => Messages.Tips.RemoveSubsonic,
        }),
        (() => Messages.FaqV3, new Func<string>[]
        {
            () => Messages.Tips.Intro, () => Messages.Tips.TimeShift, () => Messages.Tips.ProcMode, () => Messages.Tips.Phase,
            () => Messages.Tips.Block, () => Messages.Tips.Oversampling, () => Messages.Tips.Level, () => Messages.Tips.Accuracy,
            () => Messages.Tips.ExtractLevel,
        }),
        (() => Messages.FaqOutput, new Func<string>[]
        {
            () => Messages.Tips.Output, () => Messages.Tips.FileName, () => Messages.Tips.Filtering, () => Messages.Tips.Gpu,
        }),
    };

    private Func<string>? _topic;
    private bool _filling;

    public FaqView()
    {
        AutoScroll = true;
        BackColor = Color.Transparent;
        HandleCreated += (_, _) => DarkScroll.Apply(this, Theme.Current.Dark);
        Theme.Changed += OnTheme;
        UiText.OnChange(this, Fill);
        Fill();
    }

    private void OnTheme()
    {
        if (IsHandleCreated) DarkScroll.Apply(this, Theme.Current.Dark);
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing) Theme.Changed -= OnTheme;
        base.Dispose(disposing);
    }

    public void ShowContents()
    {
        _topic = null;
        Fill();
    }

    public void ShowTopic(Func<string> topic)
    {
        _topic = topic;
        Fill();
    }

    protected override void OnFontChanged(EventArgs e)
    {
        base.OnFontChanged(e);
        Fill();
    }

    protected override void OnResize(EventArgs e)
    {
        base.OnResize(e);
        Arrange();
    }

    private void Fill()
    {
        if (IsDisposed || _filling) return;
        _filling = true;
        SuspendLayout();
        foreach (Control c in Controls.Cast<Control>().ToArray()) c.Dispose();
        Controls.Clear();
        AutoScrollPosition = Point.Empty;
        if (_topic is { } topic) FillTopic(topic());
        else FillContents();
        foreach (Control c in Controls) c.Font = c.Tag is "title" or "q" or "head" ? new Font(Font, FontStyle.Bold) : Font;
        ResumeLayout();
        _filling = false;
        Arrange();
    }

    private void FillContents()
    {
        Controls.Add(Element.Para(Messages.FaqSettingsHeading, Font, "title"));
        Controls.Add(Element.Para(Messages.FaqSettingsHint));
        foreach (var (heading, topics) in Sections)
        {
            Controls.Add(Element.Para(heading(), Font, "head"));
            foreach (var topic in topics)
            {
                string text = topic();
                int nl = text.IndexOf('\n');
                Controls.Add(Element.Topic(nl < 0 ? text : text[..nl], () => ShowTopic(topic)));
            }
        }
        Controls.Add(Element.Para(Messages.FaqQuestionsHeading, Font, "title"));
        foreach (var q in Questions)
        {
            Controls.Add(Element.Para(L.F("Q: {0}", q.Ask()), Font, "q"));
            Controls.Add(Element.Para(L.F("A: {0}", q.Answer())));
            foreach (var l in q.Links)
                Controls.Add(Element.Link("• " + l.Text + (l.Detail.Length > 0 ? "\n" + l.Detail : ""), l.Url, 2, l.Text.Length));
            if (q.Note != null)
            {
                var (text, link) = q.Note();
                int at = text.IndexOf(link.Text, StringComparison.Ordinal);
                Controls.Add(Element.Link(text, link.Url, Math.Max(0, at), at < 0 ? 0 : link.Text.Length));
            }
        }
    }

    private void FillTopic(string text)
    {
        int nl = text.IndexOf('\n');
        Controls.Add(Element.Topic(Messages.FaqBack, ShowContents));
        Controls.Add(Element.Para(nl < 0 ? text : text[..nl], Font, "title"));
        if (nl >= 0) Controls.Add(Element.Para(text[(nl + 1)..]));
    }

    private void Arrange()
    {
        if (IsDisposed || _filling) return;
        int unit = Math.Max(1, Font.Height);
        int width = Math.Max(unit * 3, ClientSize.Width - SystemInformation.VerticalScrollBarWidth - unit / 3);
        int y = AutoScrollPosition.Y;
        Control? prev = null;
        foreach (Control c in Controls)
        {
            c.MaximumSize = new Size(width, 0);
            if (prev != null)
            {
                string tag = c.Tag as string ?? "";
                y += tag == "title" ? unit * 3 / 2 : tag is "head" or "q" ? unit : c is LinkLabel && prev is LinkLabel ? unit / 8 : unit / 2;
            }
            bool indent = c is LinkLabel && (c.Tag as string == "topic" || c.Text.StartsWith("• "));
            c.Location = new Point(indent ? unit * 2 / 3 : 0, y);
            y += c.Height;
            prev = c;
        }
    }
}
