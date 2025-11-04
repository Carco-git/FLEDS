# -*- coding: utf-8 -*-
import sys
import copy
import random
import six
import time
import importlib
import itertools
import os
from parameters import get_args

def import_string(dotted_path):
    """
    Import a dotted module path and return the attribute/class designated by the
    last name in the path. Raise ImportError if the import failed.
    """
    try:
        module_path, class_name = dotted_path.rsplit(".", 1)
    except ValueError:
        msg = "%s doesn't look like a module path" % dotted_path
        six.reraise(ImportError, ImportError(msg), sys.exc_info()[2])

    module = importlib.import_module(module_path)

    try:
        return getattr(module, class_name)
    except AttributeError:
        msg = 'Module "%s" does not define a "%s" attribute/class' % (
            module_path,
            class_name,
        )
        six.reraise(ImportError, ImportError(msg), sys.exc_info()[2])


def read_replacements_from_python_class(python_file_path, script_class_name):
    # replace python_file_path.
    python_file_path = python_file_path.replace(".py", "").replace("/", ".") + (
        ".NewConf" if script_class_name is None else script_class_name
    )
    new_conf_object = import_string(python_file_path)

    if hasattr(new_conf_object, "to_be_replaced"):
        return new_conf_object.to_be_replaced
    else:
        return None


def build_script(conf_root, idx, replacement=None, job_id="/tmp/tmp"):
    # build complete script.
    conf = copy.deepcopy(conf_root)
    print(conf)
    cmd = f"OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 {conf.python_path} run.py "

    # init timestamp and update the job_id.
    conf.timestamp = str(int(time.time()) + random.randint(0, 1000) + idx)
    conf.job_id = job_id
    conf.hostfile = (
        conf.hostfile if "hostfile" not in replacement else replacement["hostfile"]
    )

    # perform replacement.
    for k, v in conf.__dict__.items():
        if replacement is not None and k in replacement:
            cmd += " --{} {} ".format(k, replacement[k])
        elif v is not None:
            cmd += " --{} {} ".format(k, v)
    return cmd


def create_scripts(conf):
    # get the replacement list for each job.
    replacements = read_replacements_from_python_class(
        conf.script_path, conf.script_class_name
    )
    replacement_keys, replacement_values = (
        list(replacements.keys()),
        list(replacements.values()),
    )

    # create job scripts.
    scripts = []
    conf.job_id = job_id = f"/tmp/jobrun_logs_{str(int(time.time()))}"
    for idx, v in enumerate(itertools.product(*replacement_values)):
        replacement = dict(zip(replacement_keys, v))
        print(f"{idx+1}-th replacement conf: {replacement}.")
        scripts.append(build_script(conf, idx, replacement, job_id))
    return scripts


def create_jobs_on_node(conf, scripts):
    
    print("---------------------------------------print scripts------------------------------------------------")

    print("run jobs on the host.")
    task_count = 0

    for script in scripts:
        print("conf.num_jobs_per_node",conf.num_jobs_per_node)
        print(
            f"\n\nlaunch new task@{task_count + 1} / {len(scripts)}: {script}."
        )
        task_count +=1
    
    for script in scripts:
        os.system(script)


if __name__ == "__main__":
    
    conf = get_args()
    scripts = create_scripts(conf)
    create_jobs_on_node(conf, scripts)
