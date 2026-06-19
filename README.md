sh eagle-eye@192.168.1.32
It will ask for the eagle-eye user's password. After that you're in and can run any of those systemctl commands.
One-time setup tip — if you want to connect without a password every time, run this on the other machine:
ssh-copy-id eagle-eye@192.168.1.32
That copies your SSH key over so future logins are passwordless.

sudo systemctl restart eagle-eye
sudo systemctl status eagle-eye       # check if it's running
sudo journalctl -u eagle-eye -f       # watch live logs
sudo systemctl stop eagle-eye         # stop it
sudo systemctl start eagle-eye        # start it# eagle_eye_final
