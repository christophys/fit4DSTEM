"""A local SSH server (paramiko) that runs the commands it receives with bash in a private HOME."""
import os
import socket
import subprocess
import threading

import paramiko


class Server(paramiko.ServerInterface):
    def __init__(self, owner):
        self.o = owner

    def check_channel_request(self, kind, _id):
        return paramiko.OPEN_SUCCEEDED if kind == "session" else paramiko.OPEN_FAILED_ADMINISTRATIVELY_PROHIBITED

    def get_allowed_auths(self, _u):
        return self.o.auth

    def check_auth_password(self, u, p):
        self.o.passwords.append(p)
        ok = "password" in self.o.auth and (u, p) == (self.o.user, self.o.password)
        return paramiko.AUTH_SUCCESSFUL if ok else paramiko.AUTH_FAILED

    def check_auth_interactive(self, u, _m):
        if "keyboard-interactive" not in self.o.auth:
            return paramiko.AUTH_FAILED
        return paramiko.InteractiveQuery("", "", ("Password: ", False), ("Verification code: ", False))

    def check_auth_interactive_response(self, r):
        return paramiko.AUTH_SUCCESSFUL if list(r) == [self.o.password, "123456"] else paramiko.AUTH_FAILED

    def check_channel_exec_request(self, ch, cmd):
        self.o.commands.append(cmd.decode())
        threading.Thread(target=self._run, args=(ch, cmd.decode()), daemon=True).start()
        return True

    def _run(self, ch, cmd):
        p = subprocess.Popen(["bash", "-c", cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             env=self.o.env, cwd=self.o.env["HOME"])

        def feed():
            while True:
                b = ch.recv(65536)
                if not b:
                    break
                p.stdin.write(b)
            p.stdin.close()
        threading.Thread(target=feed, daemon=True).start()
        for b in iter(lambda: p.stdout.read1(4096), b""):
            ch.sendall(b)
        ch.send_exit_status(p.wait())
        ch.close()


class MockCluster:
    def __init__(self, home, path="", auth="password"):
        self.user, self.password, self.auth = "koch", "pw-for-test", auth
        self.passwords, self.commands = [], []
        self.env = {**os.environ, "HOME": str(home), "USER": self.user, "PATH": f"{path}:{os.environ['PATH']}"}
        self.key = paramiko.RSAKey.generate(2048)
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.address = "127.0.0.1:%d" % self.sock.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            c, _ = self.sock.accept()
            t = paramiko.Transport(c)
            t.add_server_key(self.key)
            try:
                t.start_server(server=Server(self))
            except (paramiko.SSHException, EOFError, OSError):
                pass
