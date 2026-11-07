using Utagoe.App;
using Utagoe.Ui;

namespace Utagoe.Forms;

internal sealed class FaqForm : UiWindow
{
    private static readonly WindowSlot<FaqForm> Slot = new();
    private static readonly WindowSpec Definition = new()
    {
        ClientSize = new Size(460, 440),
        Title = () => L.T("Frequently Asked Questions"),
    };

    private readonly FaqView _body;
    private readonly BitBtn _ok;

    public static void ShowFor(IWin32Window owner) => Slot.Show(owner, () => new FaqForm()).ShowContents();

    private FaqForm() : base(Definition)
    {
        _body = Element.Faq();
        _body.TabIndex = 1;
        _ok = Element.Close(new Rectangle(0, 0, 75, 25), 0);
        _ok.Click += (_, _) => Close();
        AcceptButton = _ok;
        CancelButton = _ok;

        Controls.AddRange(new Control[] { _body, _ok });
        BevelPainter.Attach(this, new Bevel(8, 8, 444, 310));

        VclScaling.Apply(this);
        Relayout();
    }

    private void ShowContents() => _body.ShowContents();

    protected override void OnResize(EventArgs e)
    {
        base.OnResize(e);
        if (_body != null) Relayout();
    }

    private void Relayout()
    {
        int frame = S(8), pad = S(16);
        int bevelBottom = ClientSize.Height - _ok.Height - S(17);
        BevelPainter.Replace(this, new Bevel(frame, frame, ClientSize.Width - frame * 2, bevelBottom - frame));
        _ok.Location = new Point((ClientSize.Width - _ok.Width) / 2, bevelBottom + S(10));
        _body.SetBounds(pad, pad, ClientSize.Width - pad * 2, bevelBottom - pad - S(6));
    }
}
