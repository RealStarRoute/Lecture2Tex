using System;
using System.IO;
using System.IO.Compression;
using System.Diagnostics;
using System.Windows.Forms;
using System.Drawing;
using System.Linq;
using System.Reflection;
using System.Security.Cryptography;
using System.Threading.Tasks;
using System.Runtime.InteropServices;

class Setup : Form {
    static readonly string here = AppDomain.CurrentDomain.BaseDirectory;
    static readonly string[][] parts = new StreamReader(Assembly.GetExecutingAssembly()
        .GetManifestResourceStream("manifest")).ReadToEnd().Trim().Split('\n')
        .Select(x => x.Trim().Split(' ')).ToArray();
    static long total = parts.Sum(x => long.Parse(x[1]));
    const long GB = 1073741824;
    static long need = total + 3*GB;
    static string gpu = "", device = "";
    static int memory;
    static bool busy;
    Label status = new Label();
    ProgressBar bar = new ProgressBar();
    TextBox path = new TextBox();
    Button install = new Button();
    Button browse = new Button();

    [DllImport("kernel32.dll")]
    static extern bool GetPhysicallyInstalledSystemMemory(out ulong kb);

    static string Detect() {
        var tool = Path.Combine(Environment.SystemDirectory,"nvidia-smi.exe");
        if (!File.Exists(tool)) tool = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
                                                    @"NVIDIA Corporation\NVSMI\nvidia-smi.exe");
        if (!File.Exists(tool)) return "未检测到 NVIDIA 驱动。本包需要支持 CUDA 的 NVIDIA 显卡。";
        var psi = new ProcessStartInfo(tool,"--query-gpu=index,name,memory.total,driver_version --format=csv,noheader,nounits")
            {UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true};
        using (var p=Process.Start(psi)) {
            if (!p.WaitForExit(10000)) throw new Exception("显卡检测超时");
            foreach (string line in p.StandardOutput.ReadToEnd().Split('\n')) {
                var a=line.Trim().Split(',');
                int v;
                if (a.Length==4 && int.TryParse(a[2],out v) && v>memory) {
                    memory=v; device=a[0].Trim();
                    gpu=a[1].Trim()+"   ·   "+v+" MiB   ·   驱动 "+a[3].Trim();
                }
            }
        }
        ulong kb;
        if (GetPhysicallyInstalledSystemMemory(out kb))
            gpu += "   ·   内存 "+(kb/1048576)+" GB";
        return memory==0 ? "未识别到 NVIDIA 显卡，请安装或更新驱动。" : gpu;
    }

    static ProcessStartInfo Python(string folder, bool test) {
        string py=Path.Combine(folder,@"python\python.exe");
        var info=new ProcessStartInfo(test ? py : Path.Combine(folder,@"python\pythonw.exe"),
            test ? "-Es -X utf8 verify.py" : @"-Es -X utf8 client\launch_client.py")
            {WorkingDirectory=folder, UseShellExecute=false, CreateNoWindow=true};
        var env=info.EnvironmentVariables;
        env.Remove("PYTHONHOME"); env.Remove("PYTHONPATH"); env.Remove("VIRTUAL_ENV");
        env["PYTHONNOUSERSITE"]="1"; env["PYTHONUTF8"]="1"; env["PYTHONIOENCODING"]="utf-8";
        env["L2T_PYTHON"]=env["PY"]=env["ASR_PY"]=py;
        env["L2T_RUNTIME"]="windows"; env["LECTURE_USAGE_SYNC_WSL"]="0";
        env["HF_HOME"]=Path.Combine(folder,"hf"); env["HF_HUB_OFFLINE"]="1";
        env["TECTONIC_CACHE_DIR"]=Path.Combine(folder,"tex-cache");
        env["TECTONIC"]=Path.Combine(folder,@"tools\bin\tectonic.exe");
        env["PATH"]=Path.Combine(folder,@"tools\bin")+";"+Path.Combine(folder,"python")+";"+env["PATH"];
        if (device!="") env["CUDA_VISIBLE_DEVICES"]=device;
        if (memory<8000) env["ASR_BATCH"]=memory<6000 ? "1" : "3";
        return info;
    }

    static void Verify(string folder) {
        var info=Python(folder,true);
        info.RedirectStandardOutput=info.RedirectStandardError=true;
        info.StandardOutputEncoding=info.StandardErrorEncoding=System.Text.Encoding.UTF8;
        using(var p=Process.Start(info)) {
            var stdout=p.StandardOutput.ReadToEndAsync();
            var stderr=p.StandardError.ReadToEndAsync();
            p.WaitForExit();
            string log=Path.Combine(folder,"install.log");
            File.WriteAllText(log,stdout.Result+"\n"+stderr.Result);
            if(p.ExitCode!=0) throw new Exception("原生环境自检失败，详见 "+log);
        }
    }

    static void Deploy(string target, Action<int,string> progress) {
        string full=Path.GetFullPath(target);
        if (full.Any(c=>c>127)) throw new Exception(@"语音库要求英文安装路径，请选择如 D:\Jixue 的位置。课程名称仍可用中文。");
        if (full.Length>75 || !Path.IsPathRooted(target)) throw new Exception("请使用不超过 75 字符的本地绝对路径。");
        if (Directory.Exists(full) || File.Exists(full)) throw new Exception("目录已存在，请选择新目录，避免覆盖已有课程。");
        var disk=new DriveInfo(Path.GetPathRoot(full));
        if (disk.DriveFormat=="FAT32" || disk.AvailableFreeSpace<need) throw new Exception("磁盘空间不足或不支持大文件，请换用 NTFS 或 exFAT。");
        if (memory==0) throw new Exception("当前仅支持 NVIDIA CUDA 显卡。");
        string stage=full+".tmp-"+Guid.NewGuid().ToString("N").Substring(0,8);
        Directory.CreateDirectory(stage);
        try {
            long done=0;
            foreach(var part in parts) {
                using(var f=File.OpenRead(Path.Combine(here,part[0])))
                using(var sha=SHA256.Create()) {
                    progress((int)(done*90/total),"校验 "+part[0]);
                    if (!BitConverter.ToString(sha.ComputeHash(f)).Replace("-","").Equals(part[2],StringComparison.OrdinalIgnoreCase))
                        throw new Exception(part[0]+" 校验失败，请重新获取该文件。");
                    f.Position=0;
                    using(var zip=new ZipArchive(f,ZipArchiveMode.Read)) {
                        int last=-1;
                        foreach(var e in zip.Entries) {
                            string dst=Path.GetFullPath(Path.Combine(stage,e.FullName));
                            if(!dst.StartsWith(stage+"\\",StringComparison.OrdinalIgnoreCase) || e.FullName.Contains(":"))
                                throw new Exception("压缩包内部路径无效");
                            Directory.CreateDirectory(Path.GetDirectoryName(dst));
                            e.ExtractToFile(dst,false);
                            done+=e.Length;
                            int pct=(int)(done*90/total);
                            if(last!=pct) progress(last=pct,"安装 "+part[0]+"   "+pct+"%");
                        }
                    }
                }
            }
            progress(93,"正在验证 GPU、语音模型和中文 PDF 编译，首次启动需要几分钟…");
            Verify(stage);
            File.Copy(Application.ExecutablePath,Path.Combine(stage,"记学.exe"));
            Directory.Move(stage,full);
            progress(100,"安装完成");
        } catch(Exception ex) {
            throw new Exception(ex.Message+"\n未完成的安装保留在 "+stage);
        }
    }

    public Setup(string desc) {
        Text="记学  ·  Windows 离线安装"; ClientSize=new Size(620,335);
        Font=new Font("Microsoft YaHei UI",10); BackColor=Color.White;
        FormBorderStyle=FormBorderStyle.FixedDialog; MaximizeBox=false; StartPosition=FormStartPosition.CenterScreen;
        var title=new Label {Text="安装记学", Font=new Font(Font.FontFamily,17,FontStyle.Bold)};
        title.SetBounds(24,16,550,42); Controls.Add(title);
        var hardware=new Label {Text=desc+"\n"+(memory>0 && memory<8000 ? "显存低于 8 GB，将减小转写批量，部分课程可能显存不足。" : "本地生成讲义  ·  需要约 "+Math.Ceiling(need/(double)GB)+" GB 可用空间")};
        hardware.SetBounds(26,63,575,58);Controls.Add(hardware);
        var drive=DriveInfo.GetDrives().Where(d=>d.IsReady && d.DriveType==DriveType.Fixed && d.DriveFormat!="FAT32")
            .OrderByDescending(d=>d.AvailableFreeSpace).FirstOrDefault();
        path.Text=Path.Combine(drive!=null && drive.Name!=Path.GetPathRoot(Environment.SystemDirectory)
          ? drive.Name : Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Jixue");
        if (path.Text.Any(c=>c>127) && drive!=null) path.Text=Path.Combine(drive.Name,"Jixue");
        path.SetBounds(28,127,460,32);Controls.Add(path);
        browse.Text="更改位置";browse.SetBounds(496,124,96,33);Controls.Add(browse);
        browse.Click+=delegate {using(var dlg=new FolderBrowserDialog()) if(dlg.ShowDialog()==DialogResult.OK)
            path.Text=Path.Combine(dlg.SelectedPath,"Jixue");};
        bar.SetBounds(28,178,564,12);Controls.Add(bar);
        status.SetBounds(26,201,570,54);Controls.Add(status);
        status.Text="请选择英文新目录。完成后自动创建桌面快捷方式。";
        install.Text="一键安装";install.SetBounds(427,265,165,46);
        install.BackColor=Color.FromArgb(135,37,36);install.ForeColor=Color.White;install.FlatStyle=FlatStyle.Flat;
        install.Enabled=memory>0;Controls.Add(install);
        FormClosing+=delegate(object s,FormClosingEventArgs e){if(busy)e.Cancel=true;};
        install.Click+=async delegate {
            string dest=path.Text.Trim();
            busy=true;install.Enabled=browse.Enabled=path.Enabled=false;
            try {
                await Task.Run(()=>Deploy(dest,(n,msg)=>BeginInvoke(new Action(()=>{bar.Value=n;status.Text=msg;}))));
                string launch=Path.Combine(dest,"记学.exe");
                try {
                    dynamic shell=Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
                    string link=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory),"记学.lnk");
                    if(!File.Exists(link)) {
                        dynamic shortcut=shell.CreateShortcut(link);
                        shortcut.TargetPath=launch;shortcut.WorkingDirectory=dest;shortcut.Save();
                    }
                } catch { MessageBox.Show("未创建快捷方式，请直接运行 "+launch); }
                busy=false;
                if(MessageBox.Show("安装成功，是否立即打开记学？","记学",MessageBoxButtons.YesNo)==DialogResult.Yes)
                    Process.Start(launch);
                Close();
            } catch(Exception ex) {
                busy=false;install.Enabled=browse.Enabled=path.Enabled=true;
                status.Text="安装未完成"; MessageBox.Show(ex.Message);
            }
        };
    }

    [STAThread] static int Main(string[] args) {
        Application.EnableVisualStyles();
        try {
            string desc=Detect();
            if(args.Length==2 && args[0]=="--verify") {
                Verify(args[1]);
            } else if(args.Length==2 && args[0]=="--install") {
                File.WriteAllText(args[1]+".log",desc+"\n");
                Deploy(args[1],(n,msg)=>File.AppendAllText(args[1]+".log",msg+"\n"));
            } else if (Path.GetFileName(Application.ExecutablePath)=="记学.exe") {
                Process.Start(Python(here,false));
            } else Application.Run(new Setup(desc));
            return 0;
        } catch(Exception ex) {
            if(args.Length==2) File.AppendAllText(args[1]+".log",ex.ToString());
            else MessageBox.Show(ex.Message,"记学");
            return 1;
        }
    }
}
