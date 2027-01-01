/*************************************************************************
 * Copyright (C) [2022] by Cambricon, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *************************************************************************/

/************************************************************************
 *
 *  @file main.c
 *
 **************************************************************************/
#include <unistd.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <fcntl.h>
#include <google/protobuf/text_format.h>
#include <google/protobuf/io/zero_copy_stream_impl.h>
#include <iostream>
#include <vector>
#include <string>
#include "parse_node.h"

void usage() {
  std::cout << "Usage:" << std::endl;
  std::cout << "[1]: src_path or src_file. (for pb)" << std::endl;
  std::cout << "[2]: dst_path or dst_file. (for prototxt)" << std::endl;
}

void listFiles(std::string dir, std::vector<std::string> &files) {
  DIR *dp = opendir(dir.c_str());
  if (dp == NULL) {  // it's not dir or not exist
    return;
  } else {
    // it is dir, grep all files
    struct dirent *dirp;
    while ((dirp = readdir(dp)) != NULL) {
      if (dirp->d_type == DT_DIR) {
        std::string sub_dir = std::string(dirp->d_name);
        if (sub_dir[sub_dir.length() - 1] != '.') {
          // is dir and not "." or ".."
          listFiles(dir + "/" + std::string(dirp->d_name), files);
        } else {
          // is "." or ".."
        }
      } else if (dirp->d_type == DT_REG || dirp->d_type == DT_UNKNOWN) {
        // is file
        files.push_back(dir + "/" + std::string(dirp->d_name));
      }
      // else maybe . or .. or else file type.
    }
    closedir(dp);
  }
}

// return true, is dir and can be visited
// else return false
bool isDir(std::string dir) {
  struct stat s;
  if (stat(dir.c_str(), &s) == 0) {
    if (s.st_mode & S_IFDIR) {
      return true;
    }
  }
  return false;
}

// return true, if not dir and can be visited
// else return false
bool isFile(std::string dir) {
  struct stat s;
  if (stat(dir.c_str(), &s) == 0) {
    if (!(s.st_mode & S_IFDIR)) {
      return true;
    }
  }
  return false;
}

// read in pb.
bool readIn(const std::string &filename, testpt::Node *proto) {
  std::string ext_pattern = ".pb";
  std::string ext = filename.substr(filename.length() - ext_pattern.length(), filename.length());
  if (ext == ext_pattern) {
    int fd = open(filename.c_str(), O_RDONLY);
    if (fd == -1) {
      std::cout << "File not found: " << filename << std::endl;
      return false;
    }
    google::protobuf::io::FileInputStream input(fd);
    input.SetCloseOnDelete(true);
    return testpt::parseBinaryNode(&input, proto);
  } else {
    std::cout << "Can't parse this file: " << filename << std::endl;
    return false;
  }
}

// write to prototxt
bool writeTo(const google::protobuf::Message *proto, const std::string &filename) {
  int fd = open(filename.c_str(), O_RDONLY);
  if (fd != -1) {
    close(fd);
    std::cout << filename << " already exists, create file failed." << std::endl;
    return false;
  }

  fd = open(filename.c_str(), O_WRONLY | O_CREAT, 0644);
  if (fd == -1) {
    std::cout << "Create file failed: " << filename << std::endl;
    return false;
  }
  google::protobuf::io::FileOutputStream *output = new google::protobuf::io::FileOutputStream(fd);
  google::protobuf::TextFormat::Print(*proto, output);
  delete output;
  close(fd);
  return true;
}

void makeDir(std::string path) {
  if (0 != access(path.c_str(), 0)) {
    mkdir(path.c_str(), 0777);
  }
}

bool dumpProto(std::string src, std::string dst) {
  testpt::Node node;
  std::cout << src << " => " << dst << std::endl;
  if (!readIn(src, &node)) {
    std::cerr << "Failed to parse " << src << std::endl;
    return false;
  }
  return writeTo(&node, dst);
}

std::string splitFileName(std::string path) {
  size_t slash = path.rfind("/");
  size_t dot = path.rfind(".");
  return path.substr(slash + 1, dot - slash - 1);
}

std::string splitPrefix(std::string root, std::string path) {
  size_t slash = path.rfind("/");
  std::string res = path.substr(root.length(), slash - root.length());
  return res;
}

std::vector<std::string> grepExtPb(std::vector<std::string> files) {
  std::string ext_pattern = ".pb";
  std::vector<std::string> res;
  for (int i = 0; i < files.size(); ++i) {
    std::string filename = files[i];
    std::string ext = filename.substr(filename.length() - ext_pattern.length(), filename.length());
    if (ext == ext_pattern) {
      res.push_back(filename);
    }
  }
  return res;
}

std::string getCurrentDir() {
  char *buffer = NULL;
  if ((buffer = getcwd(NULL, 0)) == NULL) {
    std::cout << "Get current dir failed." << std::endl;
    return std::string("");  // return empty
  } else {
    std::string current_dir = std::string(buffer);
    free(buffer);
    return current_dir + "/";
  }
  return std::string("");
}

int main(int argc, char **argv) {
  if (argc != 3) {
    usage();
    exit(0);
  }

  std::string src_path = argv[1];
  std::string dst_path = argv[2];
  src_path = (src_path[0] == '/') ? src_path : getCurrentDir() + src_path;
  dst_path = (dst_path[0] == '/') ? dst_path : getCurrentDir() + dst_path;

  if (isFile(src_path) && !isDir(dst_path)) {
    return dumpProto(src_path, dst_path) ? 0 : 1;
  } else if (isFile(src_path) && isDir(dst_path)) {
    std::string name = splitFileName(src_path);
    return dumpProto(src_path, dst_path + "/" + name + ".prototxt") ? 0 : 1;
  } else if (isDir(src_path) && isDir(dst_path)) {
    std::vector<std::string> all_files;
    std::vector<std::string> pb_files;
    listFiles(src_path, all_files);
    pb_files = grepExtPb(all_files);
    bool success = true;
    for (int i = 0; i < pb_files.size(); ++i) {
      std::string name = splitFileName(pb_files[i]);
      std::string prefix = splitPrefix(src_path, pb_files[i]);
      makeDir(dst_path + prefix + "/");
      if (!dumpProto(src_path + prefix + "/" + name + ".pb",
                     dst_path + prefix + "/" + name + ".prototxt")) {
        success = false;
      }
    }
    return success ? 0 : 1;
  } else {
    std::cout << "Can't read in from " << src_path << " and write to " << dst_path << std::endl;
  }
}
