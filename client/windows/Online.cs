using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Reflection;
using System.Security.AccessControl;
using System.Security.Principal;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

class Online {
    // Keep the interpreter under an ASCII path. Never reuse another user's tree.
    static void PrivateFolder(string path, SecurityIdentifier sid) {
        var acl=new DirectorySecurity();
        acl.SetAccessRuleProtection(true,false);
        acl.AddAccessRule(new FileSystemAccessRule(sid,FileSystemRights.FullControl,
            InheritanceFlags.ContainerInherit|InheritanceFlags.ObjectInherit,PropagationFlags.None,AccessControlType.Allow));
        var dir=Directory.CreateDirectory(path,acl);
        if ((dir.Attributes & FileAttributes.ReparsePoint)!=0 ||
            !dir.GetAccessControl().GetOwner(typeof(SecurityIdentifier)).Equals(sid))
            throw new UnauthorizedAccessException("目录不属于当前账户或为链接："+path);
        if (!dir.GetAccessControl().AreAccessRulesProtected)
            throw new UnauthorizedAccessException("请选择独立的安装目录。");
    }
    static string DataFolder(string root) {
        var parent=Directory.GetParent(root);
        return Path.Combine(parent.Parent.FullName,"记学"+parent.Name.Substring("Jixue".Length));
    }
    static string ChooseRoot() {
        string local=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),"Jixue");
        Directory.CreateDirectory(local);
        string record=Path.Combine(local,"install-v1.txt");
        var sid=WindowsIdentity.GetCurrent().User;
        string old=File.Exists(record)?File.ReadAllText(record).Trim():null;
        if(old!=null) {
            if(!Directory.Exists(old)) throw new IOException("原安装目录不可用，请检查磁盘："+old);
            if(Path.GetFileName(old)=="runtime") {
                PrivateFolder(Path.GetDirectoryName(old),sid);
                PrivateFolder(old,sid);
                PrivateFolder(DataFolder(old),sid);
                return old;
            }
            if(!(String.Equals(old,Path.Combine(local,"v1"),StringComparison.OrdinalIgnoreCase) ||
                 String.Equals(old,Path.Combine(Path.GetPathRoot(old),"Jixue-"+sid.Value),StringComparison.OrdinalIgnoreCase))
                 || !File.Exists(Path.Combine(old,".desktop")))
                throw new IOException("无法确认旧版安装目录，已保留原文件。");
            PrivateFolder(old,sid);
        }
        var choices=DriveInfo.GetDrives().Where(d=>d.IsReady && d.DriveType==DriveType.Fixed && d.DriveFormat=="NTFS")
            .OrderByDescending(d=>d.AvailableFreeSpace);
        foreach(var drive in choices) {
            if(old!=null && !String.Equals(drive.Name,Path.GetPathRoot(old),StringComparison.OrdinalIgnoreCase)) continue;
            for(int i=1;i<=9;i++) {
                string parent=Path.Combine(drive.Name,i==1?"Jixue":"Jixue-"+i);
                string dest=Path.Combine(parent,"runtime");
                string data=Path.Combine(drive.Name,i==1?"记学":"记学-"+i);
                try {
                    PrivateFolder(parent,sid);
                    PrivateFolder(data,sid);
                    if(old!=null && Directory.Exists(dest)) continue;
                    if(old==null) PrivateFolder(dest,sid);
                } catch(UnauthorizedAccessException) {continue;} catch(IOException) {continue;}
                string pending=record+".new";
                File.WriteAllText(pending,dest);
                if(old!=null) {
                    Directory.Move(old,dest);
                    try { File.Replace(pending,record,null); }
                    catch { Directory.Move(dest,old); throw; }
                } else File.Move(pending,record);
                return dest;
            }
        }
        throw new Exception("找不到可写的 NTFS 安装盘，请检查磁盘权限。");
    }
    static void Extract(string name,string root) {
        Directory.CreateDirectory(root);
        using(var zip=new ZipArchive(Assembly.GetExecutingAssembly().GetManifestResourceStream(name),ZipArchiveMode.Read)) {
            foreach(var e in zip.Entries) {
                string dst=Path.GetFullPath(Path.Combine(root,e.FullName));
                if(!dst.StartsWith(root+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException();
                Directory.CreateDirectory(Path.GetDirectoryName(dst));
                e.ExtractToFile(dst,true);
            }
        }
    }
    static string Prepare(string path) {
        using(var mutex=new Mutex(false,@"Local\JixueDesktop-v1")) {
            try {mutex.WaitOne();} catch(AbandonedMutexException) {}
            try {
                string root=path??ChooseRoot();
                if(path==null) {
                    string data=DataFolder(root);
                    string courses=Path.Combine(data,"课程资料");
                    string previous=Path.Combine(root,"data");
                    if(Directory.Exists(previous) && !File.Exists(Path.Combine(root,".storage-v2"))) {
                        if(Directory.Exists(courses)) throw new IOException("新旧课程目录同时存在，已保留两份，请先整理："+courses);
                        Directory.Move(previous,courses);
                    }
                    Directory.CreateDirectory(courses);
                    Directory.CreateDirectory(Path.Combine(data,"导出讲义"));
                    File.WriteAllText(Path.Combine(root,".storage-v2"),data);
                }
                string marker=Path.Combine(root,".desktop");
                string version=Assembly.GetExecutingAssembly().ManifestModule.ModuleVersionId.ToString();
                bool hasHotUpdate=File.Exists(Path.Combine(root,".updates","state.json")) &&
                    File.Exists(Path.Combine(root,"client","launch_client.py"));
                if(!File.Exists(Path.Combine(root,"desktop","update_boot.py")) ||
                   !File.Exists(marker)||File.ReadAllText(marker)!=version ||
                   !File.Exists(Path.Combine(root,"desktop","python","pythonw.exe")) ||
                   !File.Exists(Path.Combine(root,"client","launch_client.py"))) {
                    Extract("desktop",Path.Combine(root,"desktop"));
                    Extract("boot",Path.Combine(root,"desktop"));
                    if(!hasHotUpdate) {
                        Extract("client",root);
                    }
                    // 有热更新记录时，由固定引导器先恢复未完成的安装，再比较版本。
                    string bundle=Path.Combine(root,"desktop","bundled.zip");
                    using(var src=Assembly.GetExecutingAssembly().GetManifestResourceStream("client"))
                    using(var dst=File.Create(bundle)) src.CopyTo(dst);
                    File.WriteAllText(marker,version);
                }
                return root;
            } finally {mutex.ReleaseMutex();}
        }
    }
    [STAThread] static int Main(string[] args) {
        bool test=args.Length==2 && args[0]=="--prepare";
        if(!test) Application.EnableVisualStyles();
        try {
            if(test) {
                string root=Path.GetFullPath(args[1]);
                if(Directory.Exists(root)) throw new IOException("测试目录必须为空且不存在");
                Prepare(root);
                return 0;
            }
            string folder;
            using(var form=new Form {Text="记学", Width=450, Height=145, StartPosition=FormStartPosition.CenterScreen,
                ControlBox=false,FormBorderStyle=FormBorderStyle.FixedDialog}) {
                form.Controls.Add(new Label {Text="正在启动记学，首次打开需要展开客户端…",Left=26,Top=24,Width=395,Height=30});
                form.Controls.Add(new ProgressBar {Style=ProgressBarStyle.Marquee,Left=26,Top=65,Width=380});
                var task=Task.Run(()=>Prepare(null));
                while(!task.IsCompleted) {
                    if(!form.Visible)form.Show();
                    Application.DoEvents();Thread.Sleep(60);
                }
                folder=task.GetAwaiter().GetResult();
            }
            var psi=new ProcessStartInfo(Path.Combine(folder,"desktop","python","pythonw.exe"),"-Es -X utf8 desktop/update_boot.py")
                {WorkingDirectory=folder,UseShellExecute=false,CreateNoWindow=true};
            psi.EnvironmentVariables.Remove("PYTHONHOME");
            psi.EnvironmentVariables.Remove("PYTHONPATH");
            Process.Start(psi);
            return 0;
        } catch(Exception ex) {
            if(test) Console.Error.WriteLine(ex.Message);
            else MessageBox.Show(ex.Message,"记学启动失败");
            return 1;
        }
    }
}
